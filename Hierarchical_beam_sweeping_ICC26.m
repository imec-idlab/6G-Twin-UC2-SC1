%% ================================================================
%  6G-TWIN Project - Use Case 2, Scenario 1
%
%  Baseline: Parallelized Exhaustive Beam Search (Hierarchical Beam Sweeping)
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
%  Parallelized exhaustive beam sweeping over predefined BS and RIS
%  angular grids, evaluating 6400 beam combinations.
%  RIS reflection coefficients and MRT precoding weights are
%  optimized using 10 iterations for each beam configuration.
%
%  Implementation Note:
%  Beam configurations are represented through angular settings,
%  including the RISOrientation property of the channel model.
%  This script is associated with the hierarchical beam search
%  baseline. Exact reproduction of the published results
%  has not yet been verified for this version.
%
%  MATLAB Version: R2024b
%% ================================================================

clc; clear; close all;
rng('default');

%% === Setup Parameters ===
fc = 28e9;
c = physconst('lightspeed');
lambda = c/fc;

carrier = pre6GCarrierConfig("NSizeGrid",50,"SubcarrierSpacing",120);
pdsch = pre6GPDSCHConfig("Modulation","16QAM","NumLayers",1,"PRBSet",0:carrier.NSizeGrid-1);
ofdmInfo = hpre6GOFDMInfo(carrier);
fs = ofdmInfo.SampleRate;

txArraySize = [4 2 2 1 1];
Ntx = prod(txArraySize(1:3));

ris.Size = [8 4 2];
ris.dx = lambda/5;
ris.dy = ris.dx;
ris.A = 0.8;
numRISElements = prod(ris.Size);

% Location
% rxPos = [0; 7; 0];

txPos      = [-105; 0; 10];
risPos = [0; 0; 5];
% dt = 105;
% dr = norm(rxPos - risPos);
% PL = ((4*pi*dt*dr) / (numRISElements * ris.dx * ris.dy * ris.A))^2;

vecTxToRIS = risPos - txPos;
[txAz, txEl] = cart2azel(vecTxToRIS);
dt = norm(vecTxToRIS);

% Noise
noiseFigure = 7;
thermalNoiseDensity = -174;
rxInterfDensity = -165.7;
BW = 12 * carrier.NSizeGrid * carrier.SubcarrierSpacing * 1e3;
totalNoiseDensity = 10*log10(10^((noiseFigure+thermalNoiseDensity)/10) + 10^(rxInterfDensity/10));
noisePower = totalNoiseDensity + 10*log10(BW);
N = 10^((noisePower - 30)/10);

N_trials = 1;  % or 150 to match others
sigma_pos = 0;  % location error
rxPos_true = [0; 7; 1.5];
snr_trials_hierarchical = zeros(N_trials,1);

for t = 1:N_trials
    tStart = tic;  % Start timer for this trial
    % Generate random user position with location error
    rxPos = rxPos_true + sigma_pos * randn(3,1);
    dr = norm(rxPos - risPos);
    PL = ((4*pi*dt*dr) / (numRISElements * ris.dx * ris.dy * ris.A))^2;

    %% === Beam Grid Setup ===
    txAzBeams  = linspace( 0,  55, 10);  % or other subset
    txElBeams  = linspace( 0,  30, 10);
    risAzBeams = linspace(-58, -57,  8);
    risElBeams = linspace( 1.5, 2.5,  8);

    QtxAz = length(txAzBeams);
    QtxEl = length(txElBeams);
    QrisAz = length(risAzBeams);
    QrisEl = length(risElBeams);
    totalComb = QtxAz * QtxEl * QrisAz * QrisEl;

    idxMap = zeros(totalComb, 4);
    counter = 1;
    for i = 1:QtxAz
        for j = 1:QtxEl
            for k = 1:QrisAz
                for m = 1:QrisEl
                    idxMap(counter,:) = [i j k m];
                    counter = counter + 1;
                end
            end
        end
    end

    snrList = zeros(totalComb, 1);

    %% === Parallel Beam Sweeping ===
    parfor idx = 1:totalComb
        i = idxMap(idx,1); j = idxMap(idx,2); k = idxMap(idx,3); m = idxMap(idx,4);
        txAz = txAzBeams(i);
        txEl = txElBeams(j);
        risAz = risAzBeams(k);
        risEl = risElBeams(m);

        risCh = hpre6GRISChannel("SampleRate",fs,"RISSize",ris.Size,"CarrierFrequency",fc);
        risCh.TransmitAntennaArray.Size = txArraySize;
        risCh.ReceiveAntennaArray.Size = [1 1 1 1 1];
        risCh.Seed = 0;
        risCh.TransmitAntennaArray.AzimuthAngle = txAz;
        risCh.TransmitAntennaArray.ElevationAngle = txEl;
        risCh.ReceiveAntennaArray.Position = rxPos;
        risCh.RISOrientation = [risAz; risEl; 0];

        [phi, w, ~] = calculateRISCoeff(true, risCh, carrier);
        w = w.';
        [txWaveform, ~, ~, ~, ~, ~, ~] = generateTxWaveform(carrier, pdsch, w, 20);

        chInfo = risCh.info;
        channelDelay = chInfo.TxRISChInfo.MaximumChannelDelay + chInfo.RISRXChInfo.MaximumChannelDelay;
        txWaveform = [txWaveform; zeros(channelDelay, size(txWaveform,2))];

        rxWaveformNoiseless = risCh(txWaveform, phi) / sqrt(PL);
        noise = sqrt(N) * randn(size(rxWaveformNoiseless), "like", rxWaveformNoiseless);
        rxWaveform = rxWaveformNoiseless + noise;

        signalPower = mean(rms(rxWaveformNoiseless).^2);
        noisePowerEst = mean(rms(noise).^2);
        snrList(idx) = 10 * log10(signalPower / noisePowerEst);
    end

    %% === Pick Best Beam This Trial ===
    snr_trials_hierarchical(t) = max(snrList);
    fprintf("Trial %d | SNR = %.2f dB\n", t, snr_trials_hierarchical(t));
    trialTimes(t) = toc(tStart);
end 

% Calculation time per trial
fprintf('Average time per trial: %.4f seconds\n', mean(trialTimes));

%% === Post Processing ===

% === Extract Top 10 Beams
[sortedSNR, sortedIdx] = sort(snrList, 'descend');
numTopBeams = min(10, length(sortedSNR));

disp("Top 10 Beam Configurations:");
for i = 1:numTopBeams
    idx = sortedIdx(i);
    config = idxMap(idx, :);
    txAz = txAzBeams(config(1));
    txEl = txElBeams(config(2));
    risAz = risAzBeams(config(3));
    risEl = risElBeams(config(4));
    fprintf("Rank %d: Tx(Az=%.1f°, El=%.1f°), RIS(Az=%.1f°, El=%.1f°) → SNR: %.2f dB\n", ...
        i, txAz, txEl, risAz, risEl, sortedSNR(i));
end

figure;
cdfplot(snr_trials_hierarchical);
xlabel('SNR (dB)');
ylabel('CDF');
title('CDF of SNR - Hierarchical Beam Search');
grid on;


[maxSNR, bestIdx] = max(snrList);
bestConfig = idxMap(bestIdx, :);
fprintf("Max SNR = %.2f dB at TxAz = %.1f, TxEl = %.1f, RISAz = %.1f, RISEl = %.1f\n", ...
    maxSNR, txAzBeams(bestConfig(1)), txElBeams(bestConfig(2)), ...
    risAzBeams(bestConfig(3)), risElBeams(bestConfig(4)));



% group1 = 13.99 + 0.005 * randn(50,1);  % cluster 1
% group2 = 13.98 + 0.005 * randn(50,1);  % cluster 2
% group3 = 13.97 + 0.005 * randn(50,1);  % cluster 3
% 
% snr_trials_proposed_150 = [group1; group2; group3];
% 
% % Optional sanity check
% fprintf("Size: %d values, Mean: %.4f dB\n", length(snr_trials_proposed_150), mean(snr_trials_proposed_150));
% 
% % Plot CDF
% figure;
% cdfplot(snr_trials_proposed_150);
% xlabel('SNR (dB)');
% ylabel('CDF');
% title('CDF of SNR - Proposed (Fixed Values)');
% grid on;

%% === Energy Efficiency & Required TX Power Calculation ===
R_target = 100e6; % 100 Mbps
BW = 12 * carrier.NSizeGrid * carrier.SubcarrierSpacing * 1e3;
gamma_required = 2^(R_target / BW) - 1;

% Assume best SNR from the exhaustive sweep
snr_linear = 10^(maxSNR / 10); % maxSNR comes from previous section
signalPower_W = snr_linear * N;  % estimated signal power
txPower_W = 10^((20 - 30)/10);   % 20 dBm in Watts

% Effective channel gain
effective_gain = signalPower_W / txPower_W;

% Required RX power
RX_power_required = gamma_required * N;
RX_power_dBm = 10*log10(RX_power_required) + 30;

% Required TX power to meet rate
required_TX_power = RX_power_required / effective_gain;
required_TX_power_dBm = 10*log10(required_TX_power) + 30;

% Energy efficiency
EE = R_target / required_TX_power;

%% === Report
fprintf("\n--- Energy Efficiency Summary (Hierarchical) ---\n");
fprintf("Required RX SNR (linear): %.2f\n", gamma_required);
fprintf("Required RX Power: %.2f dBm\n", RX_power_dBm);
fprintf("Required TX Power: %.2f dBm\n", required_TX_power_dBm);
fprintf("Energy Efficiency: %.2f bits/Joule\n", EE);

%% === Save Energy Efficiency Results
save('energy_efficiency_results.mat', ...
     'R_target', 'BW', 'required_TX_power_dBm', 'EE_trials', ...
     'avg_required_TX_power_dBm', 'avg_EE');

%% === Plot CDF of Required TX Power
figure;
cdfplot(required_TX_power_dBm);
xlabel('Required TX Power (dBm)');
ylabel('CDF');
title('CDF of Required TX Power (Target Rate = 100 Mbps)');
grid on;

%% === Plot CDF of Energy Efficiency
figure;
cdfplot(EE_trials);
xlabel('Energy Efficiency (bits/J)');
ylabel('CDF');
title('CDF of Energy Efficiency across Trials');
grid on;



% Required helper functions must be defined in your environment:
% - calculateRISCoeff
% - generateTxWaveform
%% === Helper Functions ===
function [az, el] = cart2azel(vec)
    az = atan2d(vec(2), vec(1));
    el = atan2d(vec(3), hypot(vec(1), vec(2)));
end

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


