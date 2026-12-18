%% ================================================================
%  6G-TWIN Project - Use Case 2, Scenario 1
%
%  Baseline: Conventional Multi-Armed Bandit (MAB) Beam Selection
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
%  Conventional MAB-based RIS beam selection using an Upper
%  Confidence Bound (UCB) policy over a fixed angular codebook.
%  The algorithm does not use position information for beam
%  selection, Gaussian prior initialization, or adaptive
%  codebook refinement.
%
%  RIS reflection coefficients and MRT precoding weights are
%  optimized for each selected beam configuration.
%
%  Configurable Parameters:
%  - Full codebook size (Q): 450 codewords
%      azGrid: 30 azimuth angles
%      elGrid: 15 elevation angles
%
%  - Beam evaluation budget (maxTrials): 15 or 30 codewords
%
%  - Position uncertainty (sigma_pos): 0, 3 or 5 meters
%
%  - Number of Monte Carlo trials (N_trials): 150
%
%  - UCB exploration parameter (alpha): 2
%      Defined inside the selectUCB() function.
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
%  property of the CDL-based channel model. RIS reflection
%  coefficients are optimized separately.
%
%  Unvisited codewords are selected sequentially before the
%  reward-based UCB selection stage.
%
%  Exact reproduction of the published numerical results
%  has not yet been verified for this version.
%
%  MATLAB Version: R2024b
%% ================================================================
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

%% === Locations ===
hBS  = 0;%10;    % BS height
hRIS = 0;%5;     % RIS height (wall-mounted)
hUE0 = 0;%1.5;   % nominal UE height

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

%% === Monte Carlo for Pure MAB-Based Beam Sweeping ===
sigma_pos = 0;%5.5;             % Keep if you want to randomize RX position
N_trials = 150;
SNR_trials = zeros(N_trials, 1);
best_beam_indices = zeros(N_trials, 1);
trialTimes = zeros(N_trials,1);

maxTrials = 30;   % Number of MAB sweeps per trial
codewords_scanned_MAB = zeros(N_trials, 1);

for t = 1:N_trials
    tStart = tic;  % Start timer for this trial
    counts = zeros(Q,1);    % Track beam counts for each codeword
    rewards = zeros(Q,1);   % Track cumulative SNR for each codeword
    total_trials = 0;

    % RX position, can include error or not
    rxPos = rxPos_true + sigma_pos * randn(3,1);
    vecRISToRx = rxPos - risPos;
    dr = norm(vecRISToRx);
    PL = ((4*pi*dt*dr)/(numRISElements * ris.dx * ris.dy * ris.A))^2;

    release(risCh);
    risCh.ReceiveAntennaArray.Position = rxPos;

    for k = 1:maxTrials
        q = selectUCB(counts, rewards, total_trials);  % Picks from all Q codewords
        release(risCh);
        risCh.Seed = 0;
        risCh.TransmitAntennaArray.AzimuthAngle = txAz;
        risCh.TransmitAntennaArray.ElevationAngle = txEl;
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
        noisePowerEst = mean(rms(noise).^2);
        SNR = 10 * log10(signalPower / noisePowerEst);

        counts(q) = counts(q) + 1;
        rewards(q) = rewards(q) + SNR;
        total_trials = total_trials + 1;
    end

    meanSNRs = rewards ./ max(counts,1); % Avoid div-by-zero
    codewords_scanned_MAB(t) = sum(counts > 0);  % Unique beams tried during UCB

    [SNR_trials(t), best_beam_indices(t)] = max(meanSNRs);

    fprintf("MAB Trial %d | RxPos = [%.2f %.2f %.2f] | Best Beam SNR = %.2f dB\n", ...
        t, rxPos(1), rxPos(2), rxPos(3), SNR_trials(t));

    trialTimes(t) = toc(tStart);  % Store elapsed time for this trial
end

fprintf("[MAB only] Avg SNR over %d trials: %.2f dB\n", N_trials, mean(SNR_trials));
fprintf('Average time per trial: %.4f seconds\n', mean(trialTimes));

%% === Reporting ===
fprintf("[MAB only] Avg SNR: %.2f dB\n", mean(SNR_trials));
fprintf("[MAB only] Avg codewords scanned per trial: %.2f\n", mean(codewords_scanned_MAB));
fprintf("[MAB only] Avg time per trial: %.4f s\n", mean(trialTimes));

%% === CDF of SNR
figure;
cdfplot(SNR_trials);
xlabel('SNR (dB)');
ylabel('CDF');
title('CDF of SNR - MAB Only Beamforming');
grid on;

%% === Average SNR vs. Codewords Scanned
unique_codewords_MAB = unique(codewords_scanned_MAB);
avg_snr_by_codewords_MAB = arrayfun(@(x) mean(SNR_trials(codewords_scanned_MAB == x)), unique_codewords_MAB);

figure;
plot(unique_codewords_MAB, avg_snr_by_codewords_MAB, 'gs-', 'LineWidth', 1.5);
xlabel('Number of Codewords Scanned');
ylabel('Average SNR (dB)');
title('Avg SNR vs. Codewords Scanned - MAB Only');
grid on;


%% === Select Best Beam ===
SNR_mean = mean(SNR_trials, 2);
[bestSNR, bestIdx] = max(SNR_mean);
bestBeam = risCodebook{bestIdx};
fprintf("[MAB only] Best RIS Az: %.1f°, El: %.1f° | Avg SNR: %.2f dB\n", ...
        bestBeam(1), bestBeam(2), bestSNR);

%% === Energy Efficiency Analysis ===
R_target = 100e6;  % Target rate (100 Mbps)
BW = 12 * carrier.NSizeGrid * carrier.SubcarrierSpacing * 1e3;  % Hz
txPower_dBm = txPower;
txPower_Watts = 10^((txPower_dBm - 30)/10);  % Convert dBm to W

% Required RX power to achieve target rate
gamma_required = 2^(R_target / BW) - 1;  % SNR (linear)
RX_power_required = gamma_required * N;  % W

% Estimate received signal power for each trial (from SNR)
SNR_linear_trials = 10.^(SNR_trials / 10);
signal_power_trials = SNR_linear_trials * N;

% Effective channel gain and required TX power per trial
effective_gain = signal_power_trials / txPower_Watts;
required_TX_power = RX_power_required ./ effective_gain;  % W
required_TX_power_dBm = 10 * log10(required_TX_power) + 30;  % dBm

% Energy efficiency per trial (bits per Joule)
EE_trials = R_target ./ required_TX_power;

% Summary statistics
avg_required_TX_power_dBm = mean(required_TX_power_dBm);
avg_EE = mean(EE_trials);

fprintf("\n--- Energy Efficiency Summary (Target Rate = %.1f Mbps) ---\n", R_target/1e6);
fprintf("Required RX SNR (linear): %.2f\n", gamma_required);
fprintf("Required RX Power: %.2f dBm\n", 10*log10(RX_power_required) + 30);
fprintf("Average Required TX Power: %.2f dBm\n", avg_required_TX_power_dBm);
fprintf("Average Energy Efficiency: %.2f bits/J\n", avg_EE);

%% === Save EE Results
save('energy_efficiency_results_MAB_PI.mat', ...
     'R_target', 'BW', 'required_TX_power_dBm', 'EE_trials', ...
     'avg_required_TX_power_dBm', 'avg_EE');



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

function [az, el] = cart2azel(vec)
    az = atan2d(vec(2), vec(1));
    el = atan2d(vec(3), hypot(vec(1), vec(2)));
end


function q = selectUCB(counts, rewards, total_trials)
    alpha = 2; % Exploration parameter
    Q = length(counts);
    scores = zeros(Q,1);
    for i = 1:Q
        if counts(i) == 0
            q = i;
            return;
        end
        avgReward = rewards(i) / counts(i);
        confidence = sqrt(alpha * log(total_trials + 1) / counts(i));
        scores(i) = avgReward + confidence;
    end
    [~, q] = max(scores);
end
