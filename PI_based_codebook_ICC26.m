%% ================================================================
%  6G-TWIN Project - Use Case 2, Scenario 1
%
%  Baseline: Position Information (PI)-Based Beam Selection
%
%  Associated Publication:
%  Adaptive Position-Guided Multi-Armed Bandit for Beam Refinement
%  in mmWave RIS
%
%  Authors:
%  E. A. Beyazıt, A. Belogaev, M. C. Botero and J. Famaey
%
%  Published in: IEEE International Conference on Communications
%  (ICC 2026), Glasgow, United Kingdom, 2026.
%
%  DOI: 10.1109/ICC59461.2026.11587962
%
%  Description:
%  Position-guided beam selection based on the estimated UE
%  location. Candidate beams are ranked according to their angular
%  distance from the estimated direction.
%
%  The selected subset of codewords is exhaustively evaluated
%  using RIS phase optimization and MRT precoding.
%
%  Configurable Parameters:
%  - Full codebook size (Q): 450 codewords
%      azGrid: 30 azimuth angles
%      elGrid: 15 elevation angles
%
%  - Beam sweeping budget (N_beams_PI): 30 or 450 codewords
%
%  - Position uncertainty (sigma_pos): 0, 3 or 5 meters
%
%  - Number of Monte Carlo trials (N_trials): 150
%
%  - Phase optimization iterations (numIter): 10
%      Defined inside the calculateRISCoeff() function.
%
%  - Transmit power (txPower): 20 dBm
%
%  - Random seed: rng(0)
%
%  Implementation Note:
%  Beam configurations are represented using the RISOrientation
%  property of the channel model. This version includes
%  post-publication modifications and has not been verified
%  to exactly reproduce the published numerical results.
%
%  MATLAB Version: R2024b
%% ================================================================

clc; clear; close all;
rng(0);
clc; clear; close all;
rng(0);

%% === System Parameters ===
fc = 28e9;
c = physconst('lightspeed');
carrier = pre6GCarrierConfig("NSizeGrid", 50, "SubcarrierSpacing", 120);
pdsch = pre6GPDSCHConfig("Modulation", "16QAM", "NumLayers", 1, ...
    "PRBSet", 0:carrier.NSizeGrid-1);
ofdmInfo = hpre6GOFDMInfo(carrier);
fs = ofdmInfo.SampleRate;

%% === RIS and Arrays ===
txArraySize = [4 2 2 1 1];
ris.Size = [8 4 2];
ris.dx = c / fc / 5;
ris.dy = ris.dx;
ris.A = 0.8;
numRISElements = prod(ris.Size);

%% === RIS Channel Object ===
risCh = hpre6GRISChannel("SampleRate", fs, "RISSize", ris.Size, "CarrierFrequency", fc);
risCh.TransmitAntennaArray.Size = txArraySize;
risCh.ReceiveAntennaArray.Size = [1 1 1 1 1];
risCh.Seed = 0;

%% === Locations (3D) ===
hBS  = 0; %10;    % BS height
hRIS = 0; %5;     % RIS height (wall-mounted)
hUE0 = 0; %1.5;   % nominal UE height

txPos      = [-105; 0; hBS];
risPos     = [0;    0; hRIS];
rxPos_true = [0;    7; hUE0];

vecTxToRIS = risPos - txPos;
[txAz, txEl] = cart2azel(vecTxToRIS);
dt = norm(vecTxToRIS);

%% === Noise & Power ===
txPower = 20; % dBm
noiseFigure = 7;
thermalNoiseDensity = -174;
rxInterfDensity = -165.7;
BW = 12 * carrier.NSizeGrid * carrier.SubcarrierSpacing * 1e3;
totalNoiseDensity = 10*log10(10^((noiseFigure + thermalNoiseDensity)/10) + ...
                              10^(rxInterfDensity/10));
noisePower = totalNoiseDensity + 10*log10(BW);
N = 10^((noisePower - 30)/10);

%% === Codebook Definition ===
azGrid = linspace(-60, 60, 30);
elGrid = linspace(-30, 30, 15);
[azMesh, elMesh] = meshgrid(azGrid, elGrid);
Q = numel(azMesh);
risCodebook = arrayfun(@(i) [azMesh(i); elMesh(i); 0], 1:Q, 'UniformOutput', false);

%% === Monte Carlo over Location Error ===
sigma_pos = 0;
N_trials = 250;

%added after writing the paper
rng(0);  % fix random seed just once at the top
rxErrors = sigma_pos * randn(3, N_trials);
rxPositions = rxPos_true + rxErrors;
%%

SNR_trials = zeros(N_trials, 1);
best_beam_indices = zeros(N_trials, 1);
trialTimes = zeros(N_trials,1);

for t = 1:N_trials
    tStart = tic;  % Start timer for this trial
    %before writing the paper
    % rxPos = rxPos_true + sigma_pos * randn(3,1);  

    %added after writing the paper
    rxPos = rxPositions(:,t);  % use precomputed position

    vecRISToRx = rxPos - risPos;
    dr = norm(vecRISToRx);
    PL = ((4*pi*dt*dr)/(numRISElements * ris.dx * ris.dy * ris.A))^2;

    release(risCh);
    risCh.ReceiveAntennaArray.Position = rxPos;

    %% === Estimate direction and select beams via PI ===
    [estAz, estEl] = cart2azel(vecRISToRx);
    
    azels = cell2mat(risCodebook);  % size [2 × Q]
    azDiff = azels(1,:) - estAz;
    elDiff = azels(2,:) - estEl;
    dist2 = azDiff.^2 + elDiff.^2;
    
    % Select top-N closest beams
    N_beams_PI = 30;  %450 or 30 Can be tunable
    [~, sortedIdx] = sort(dist2);
    subsetIdx = sortedIdx(1:N_beams_PI);
    sweptCodebook = risCodebook(subsetIdx);
    
    SNRs_this_trial = zeros(Q, 1);  % Keep size Q to store at full index positions

    for i = 1:N_beams_PI
        q = subsetIdx(i);  % Actual index in the full codebook
    
        release(risCh);
        risCh.Seed = 0;
        risCh.TransmitAntennaArray.AzimuthAngle = txAz;
        risCh.TransmitAntennaArray.ElevationAngle = txEl;
        
% NOTE: RISOrientation is used as a beam-steering parametrization.
% The channel model maps it to element-wise phase gradients (Eq. 4),
% not physical mechanical rotation.
        risCh.RISOrientation = risCodebook{q};
    
        [phi, w, ~] = calculateRISCoeff(true, risCh, carrier);
        w = w.';
    
        [txWaveform, ~, ~, ~, ~, ~, ~] = generateTxWaveform(carrier, pdsch, w, txPower);
        chInfo = risCh.info;
        channelDelay = chInfo.TxRISChInfo.MaximumChannelDelay + chInfo.RISRXChInfo.MaximumChannelDelay;
        txWaveform = [txWaveform; zeros(channelDelay, size(txWaveform,2))];
    
        rxWaveform_noiseless = risCh(txWaveform, phi) / sqrt(PL);
        noise = sqrt(N) * randn(size(rxWaveform_noiseless), 'like', rxWaveform_noiseless);
        rxWaveform = rxWaveform_noiseless + noise;
    
        signalPower = mean(rms(rxWaveform).^2);
        signalPower_trials(t) = signalPower;  % Save it

        noisePowerEst = mean(rms(noise).^2);
        SNRs_this_trial(q) = 10 * log10(signalPower / noisePowerEst);
    end


    % Select best beam for this trial
    [SNR_trials(t), best_beam_indices(t)] = max(SNRs_this_trial);
    codewords_scanned_PI(t) = N_beams_PI;
    
    fprintf("Trial %d | RxPos = [%.2f %.2f %.2f] | Best Beam SNR = %.2f dB\n", ...
            t, rxPos(1), rxPos(2), rxPos(3), SNR_trials(t));
    trialTimes(t) = toc(tStart);

end

% Final report
fprintf("[PI-based + MRT] Avg SNR over %d trials: %.2f dB\n", N_trials, mean(SNR_trials));

fprintf('Average time per trial: %.4f seconds\n', mean(trialTimes));


%% === Select Best Beam ===
SNR_mean = mean(SNR_trials, 2);
[bestSNR, bestIdx] = max(SNR_mean);
bestBeam = risCodebook{bestIdx};
fprintf("[PI-based + MRT] Best RIS Az: %.1f°, El: %.1f° | Avg SNR: %.2f dB\n", ...
        bestBeam(1), bestBeam(2), bestSNR);

figure;
cdfplot(SNR_trials);
xlabel('SNR (dB)');
ylabel('CDF');
title('CDF of SNR - PI Only Beamforming');
grid on;

unique_codewords_PI = unique(codewords_scanned_PI);
avg_snr_by_codewords_PI = arrayfun(@(x) mean(SNR_trials(codewords_scanned_PI == x)), unique_codewords_PI);

figure;
plot(unique_codewords_PI, avg_snr_by_codewords_PI, 'ro-', 'LineWidth', 1.5);
xlabel('Number of Codewords Scanned');
ylabel('Average SNR (dB)');
title('Avg SNR vs. Codewords Scanned - PI Only');
grid on;

fprintf("[PI-only] Avg SNR: %.2f dB\n", mean(SNR_trials));
fprintf("[PI-only] Avg codewords scanned per trial: %.2f\n", mean(codewords_scanned_PI));
fprintf("[PI-only] Avg time per trial: %.4f s\n", mean(trialTimes));


%% === Parameters
R_target = 100e6;  % Target rate: 100 Mbps
% BW = 12 * carrier.NSizeGrid * carrier.SubcarrierSpacing * 1e3;  % in Hz
% txPower_dBm = 20; 
txPower_Watts = 10^((txPower - 30)/10);  % Convert dBm to Watts

%% === 1. Required RX Power to meet target rate
gamma_required = 2^(R_target / BW) - 1;         % Required SNR (linear)
RX_power_required = gamma_required * N;         % Required RX power (Watts)

%% === 2. Effective channel gain (per trial)
% signalPower_trials must be filled during simulation!
% signalPower_trials(t) = mean(rms(rxWaveform).^2);
effective_gain = signalPower_trials / txPower_Watts;  % Gain = P_rx / P_tx

%% === 3. Required TX Power to achieve target rate
required_TX_power = RX_power_required ./ effective_gain;     % in Watts
required_TX_power_dBm = 10*log10(required_TX_power) + 30;    % in dBm

%% === 4. Energy Efficiency (bits per Joule)
EE_trials = R_target ./ required_TX_power;

%% === 5. Save & Display Summary
avg_required_TX_power_dBm = mean(required_TX_power_dBm);
avg_EE = mean(EE_trials);

fprintf("\n--- Energy Efficiency Summary (Target Rate = %.1f Mbps) ---\n", R_target/1e6);
fprintf("Required RX SNR (linear): %.2f\n", gamma_required);
fprintf("Required RX Power: %.2f dBm\n", 10*log10(RX_power_required) + 30);
fprintf("Average Required TX Power: %.2f dBm\n", avg_required_TX_power_dBm);
fprintf("Average Energy Efficiency: %.2f bits/J\n", avg_EE);

%% === Optional: Save results
save('energy_efficiency_results.mat', ...
     'R_target', 'BW', 'required_TX_power_dBm', 'EE_trials', ...
     'avg_required_TX_power_dBm', 'avg_EE');

figure;
cdfplot(required_TX_power_dBm);
xlabel('Required TX Power (dBm)');
title('CDF of Required TX Power for 100 Mbps');
grid on;

figure;
cdfplot(EE_trials);
xlabel('Energy Efficiency (bits/J)');
title('CDF of Energy Efficiency across Trials');
grid on;


%% === Helper Functions ===
function [risElementCoeff,w,Htot] = calculateRISCoeff(enableRIS,risCh,carrier)
    
    % Initialize RIS element coefficients (gain = 1 and random phase)
    numRISElements = prod(risCh.RISSize);
    theta = 2*pi*rand(1,numRISElements); % uniformly distributed phases in [0, 2*pi]
    risElementCoeff = exp(1i*theta);
    % If the RIS algorithm is disabled, this is the value used in the
    % simulation

    [G,h] = getRISChannelFreqResponse(risCh,carrier);

    H = h*diag(risElementCoeff)*G;

    % Calculate precoding weights using MRT (maximum ratio transmission)
    w = H'/norm(H);

    if enableRIS
        numIter = 10;  % Number of iterations
        Htot = zeros(numIter+1,1); % Total channel H*wf. Used to check convergence
        Htot(1) = H*w;
        for n = 1:numIter
            % Need to calculate B = h*diag(G*w), where w is the transmitter
            % precoding vector, G is the transmitter to RIS channel matrix and
            % h is the RIS to receiver channel matrix. B is used to calculate
            % the new RIS phase values theta as -angle(B)
            B = h*diag(G*w);

            % Calculate the new phase vector phi that compensates for the phase changes in hr, G and w
            theta = -angle(B);

            % New RIS coefficients
            risElementCoeff = exp(1i*theta); 

            % New combined channel matrix H
            H = h*diag(risElementCoeff)*G;            

            % Get new weights w based on new channel matrix H
            w = H'/norm(H);

            % Overall channel response for this iteration. Used to check
            % convergence
            Htot(n+1) = H*w;
        end
    else
        Htot = H*w;
    end
end

function [G,h] = getRISChannelFreqResponse(risCh,carrier)
    % Calculate the overall RIS channel response averaging the 
    % channel response, that is, one channel matrix for the whole
    % bandwidth, and not per resource element. 
    [TxRISGrid,RISRxGrid] = channelResponse(risCh,carrier);
    
    h = zeros(size(RISRxGrid,3),size(RISRxGrid,4));
    RISRxGrid = mean(RISRxGrid,[1 2]); % assume flat in time and freq
    h(:,:) = RISRxGrid(1,1,:,:);

    G = zeros(size(TxRISGrid,3),size(TxRISGrid,4));
    TxRISGrid = mean(TxRISGrid,[1 2]); % assume flat in time and freq
    G(:,:) = TxRISGrid(1,1,:,:);
end

function [txWaveform,pdschSymbols,pdschIndices,dmrsSymbols,dmrsIndices,waveformInfo,pdschGrid] ...
    = generateTxWaveform(carrier,pdsch,wtx,txPower)

    nTxAnts = length(wtx);

    % PDSCH and PDSCH DM-RS
    [pdschIndices,pdschInfo] = hpre6GPDSCHIndices(carrier,pdsch);
    pdschBits = randi([0 1],pdschInfo.G,1);
    pdschSymbols = hpre6GPDSCH(carrier,pdsch,pdschBits);
    
    dmrsSymbols = hpre6GPDSCHDMRS(carrier,pdsch);
    dmrsIndices = hpre6GPDSCHDMRSIndices(carrier,pdsch);
    
    % PDSCH precoding
    pdschSymbolsPrecoded = pdschSymbols*wtx;
    
    % Grid
    pdschGrid = hpre6GResourceGrid(carrier,nTxAnts);
    
    [~,pdschAntIndices] = nrExtractResources(pdschIndices,pdschGrid);
    pdschGrid(pdschAntIndices) = pdschSymbolsPrecoded;
    
    % PDSCH DM-RS precoding and mapping
    for p = 1:size(dmrsSymbols,2)
        [~,dmrsAntIndices] = nrExtractResources(dmrsIndices(:,p),pdschGrid);
        pdschGrid(dmrsAntIndices) = pdschGrid(dmrsAntIndices) + dmrsSymbols(:,p)*wtx(p,:);
    end
    
    % OFDM Modulation
    [txWaveform,waveformInfo] = hpre6GOFDMModulate(carrier,pdschGrid);

    % Scale power of transmitted signal to desired value.
    txWaveform = scalePower(txWaveform,txPower);
end

function  waveform = scalePower(waveform,desiredPower)
    % Scale input WAVEFORM to achieve the desiredPower in dBm
    K = sqrt((1/mean(rms(waveform).^2))*10^((desiredPower-30)/10));
    waveform = K*waveform;
end

function [pdschEq,pdschRx] = decodePDSCH(rxWaveform,carrier,pdsch,pdschIndices,dmrsSymbols,dmrsIndices)
    
    % OFDM demodulation
    rxGrid = hpre6GOFDMDemodulate(carrier,rxWaveform);
    
    % Channel estimation
    [estChGridLayers,noiseEst] = hpre6GChannelEstimate(carrier,rxGrid,dmrsIndices,dmrsSymbols,...
        'CDMLengths',pdsch.DMRS.CDMLengths);
    
    % Equalization
    [pdschRx,pdschHest] = nrExtractResources(pdschIndices,rxGrid,estChGridLayers);
    [pdschEq,~] = nrEqualizeMMSE(pdschRx,pdschHest,noiseEst);
end

%% === Utility Functions ===
function [az, el] = cart2azel(vec)
    vec = vec / norm(vec);
    az = atan2d(vec(2), vec(1));
    el = asind(vec(3));
end
