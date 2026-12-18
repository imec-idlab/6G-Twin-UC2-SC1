%% ================================================================
%  6G-TWIN Project - Use Case 2, Scenario 1
%
%  Adaptive Position-Guided Multi-Armed Bandit for Beam Refinement
%  in mmWave RIS
%
%  Code Author: Esra Aycan Beyazit
%  Affiliation: University of Antwerp - imec, IDLab, Belgium
%  Contact: esra.aycanbeyazit@uantwerpen.be
%
%  Paper Authors:
%  E. A. Beyazit, A. Belogaev, M. C. Botero and J. Famaey
%
%  Published in: IEEE International Conference on Communications
%  (ICC 2026), Glasgow, United Kingdom, 2026.
%
%  DOI: 10.1109/ICC59461.2026.11587962
%
%  Description:
%  Adaptive PI-guided multi-armed bandit for RIS beam selection
%  with two-stage codebook refinement under position uncertainty.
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
txPos = [-105; 0; 0];
risPos = [0; 0; 0];
rxPos_true = [0; 7; 0];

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
Qfull = numel(azMesh);
fullCodebook = arrayfun(@(i) [azMesh(i); elMesh(i); 0], 1:Qfull, 'UniformOutput', false);
fullIDs = (1:Qfull).';

%% === Prior-Weighted MAB Parameters (original) ===
sigma_pos = 0;
sigma_az = 20;
sigma_el = 10;
prior_strength = 1;
avgSNR_prior = 13;
maxTrials = 30;         % 15 or 30 beam evaluations per Monte Carlo trial
N_trials = 10;          % use 150 for the paper's Table II comparison

%% === Two-level refinement ===
enableRefinement = true; % false: original full-codebook search for comparison
% Half-widths in integer grid steps (not degrees). Keep the original grid.
% Level 1: +/-3 steps; Level 2: +/-1 step inside Level 1.
refocusSteps = [3 3; 1 1];  % columns: azimuth, elevation
refocusAt = floor([maxTrials/2, 3*maxTrials/4]);

assert(maxTrials >= 4 && maxTrials == floor(maxTrials), 'maxTrials must be an integer >= 4.');
assert(N_trials >= 1 && N_trials == floor(N_trials), 'N_trials must be a positive integer.');

%% === Raw data and tracking ===
trialTimes = zeros(N_trials,1);
SNR_trials = zeros(N_trials,1);       
SNR_trials_bestMeasured = zeros(N_trials,1);
SNR_trials_selectedMeasuredMean = zeros(N_trials,1);
SNR_trials_bestMeasuredMean = zeros(N_trials,1); 

best_beam_indices = zeros(N_trials,1); 
best_measured_indices = zeros(N_trials,1);

codewords_scanned_per_trial = zeros(N_trials,1); 
unique_codewords_per_trial = zeros(N_trials,1);
snr_vs_trial_matrix = nan(N_trials,maxTrials);
scanned_codeword_indices = zeros(N_trials,maxTrials);
cum_scanned_matrix = zeros(N_trials,maxTrials);
cum_unique_matrix = zeros(N_trials,maxTrials);
level_history = zeros(N_trials,maxTrials);
codebook_sizes = nan(N_trials,3);
refocus_center_ids = nan(N_trials,2);
active_id_history = cell(N_trials,3);
rx_positions = zeros(3,N_trials);
phase_coefficients = complex(zeros(N_trials,maxTrials,numRISElements));

for t = 1:N_trials
    tStart = tic;
    % --- Original position, path loss and channel setup ---
    rxPos = rxPos_true + sigma_pos * randn(3,1);
    rx_positions(:,t) = rxPos;
    vecRISToRx = rxPos - risPos;
    dr = norm(vecRISToRx);
    PL = ((4*pi*dt*dr)/(numRISElements * ris.dx * ris.dy * ris.A))^2;

    release(risCh);
    risCh.ReceiveAntennaArray.Position = rxPos;
    [estAz, estEl] = cart2azel(vecRISToRx);

    % Start each trial with the original full 450-codeword set.
    activeIDs = fullIDs;
    risCodebook = fullCodebook(activeIDs);
    Q = numel(activeIDs);
    codebook_sizes(t,1) = Q;
    active_id_history{t,1} = activeIDs;

    % --- Original Gaussian prior and UCB initialization ---
    prior_weights = exp(-0.5 * ( ((azMesh(:) - estAz).^2) / sigma_az^2 + ...
                                 ((elMesh(:) - estEl).^2) / sigma_el^2 ));
    min_prior = 1e-4;
    prior_weights = max(prior_weights, min_prior);
    prior_weights = prior_weights / sum(prior_weights);
    counts = prior_strength * prior_weights;
    rewards = counts * avgSNR_prior;
    total_trials = sum(counts);

    % Real measurements are independent of bandit pseudo-counts and resets.
    measuredCounts = zeros(Qfull,1);
    measuredRewards = zeros(Qfull,1);
    stageMeasuredCounts = zeros(Q,1);
    stageMeasuredRewards = zeros(Q,1);
    bestSNR_so_far = -inf;
    bestID_so_far = 0;
    refocus_done = 0;

    for k = 1:maxTrials
        q = selectUCB(counts, rewards, total_trials);
        fullID = activeIDs(q);
        level_history(t,k) = refocus_done;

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

        % --- Original bandit update ---
        counts(q) = counts(q) + 1;
        rewards(q) = rewards(q) + SNR;
        total_trials = total_trials + 1;

        % --- Record actual evaluations, not prior pseudo-counts ---
        measuredCounts(fullID) = measuredCounts(fullID) + 1;
        measuredRewards(fullID) = measuredRewards(fullID) + SNR;
        stageMeasuredCounts(q) = stageMeasuredCounts(q) + 1;
        stageMeasuredRewards(q) = stageMeasuredRewards(q) + SNR;
        snr_vs_trial_matrix(t,k) = SNR;
        scanned_codeword_indices(t,k) = fullID;
        phase_coefficients(t,k,:) = reshape(phi,1,1,[]);
        cum_scanned_matrix(t,k) = k;
        cum_unique_matrix(t,k) = nnz(measuredCounts);

        if SNR > bestSNR_so_far
            bestSNR_so_far = SNR;
            bestID_so_far = fullID;
        end

        % --- Multi-level codebook refinement ---
        % Narrow the current set around the best measured beam so far.
        % The center is always retained; no fallback to the full codebook.
        if enableRefinement && refocus_done < 2 && k == refocusAt(refocus_done+1)
            nextLevel = refocus_done + 1;
            assert(ismember(bestID_so_far,activeIDs),'Refinement center is outside active codebook.');
            activeIDs = refineCodebookIDs(activeIDs,bestID_so_far, ...
                size(azMesh),refocusSteps(nextLevel,1),refocusSteps(nextLevel,2));
            risCodebook = fullCodebook(activeIDs);
            Q = numel(activeIDs);
            refocus_center_ids(t,nextLevel) = bestID_so_far;
            codebook_sizes(t,nextLevel+1) = Q;
            active_id_history{t,nextLevel+1} = activeIDs;

            % Reset bandit statistics as in Algorithm 4.
            counts = prior_strength * ones(Q,1)/Q;
            rewards = counts * avgSNR_prior;
            total_trials = sum(counts);
            stageMeasuredCounts = zeros(Q,1);
            stageMeasuredRewards = zeros(Q,1);
            refocus_done = nextLevel;
            center = fullCodebook{bestID_so_far};
            fprintf('Refocus %d at k=%d | Az=%.2f El=%.2f | Q=%d\n', ...
                nextLevel,k,center(1),center(2),Q);
        end
    end

    % Preserve original reported score for comparison; exclude unmeasured arms.
    meanSNRs = rewards ./ max(counts,1);
    meanSNRs(stageMeasuredCounts == 0) = -inf;
    [SNR_trials(t), localBestIdx] = max(meanSNRs);
    best_beam_indices(t) = activeIDs(localBestIdx);
    SNR_trials_selectedMeasuredMean(t) = stageMeasuredRewards(localBestIdx) / stageMeasuredCounts(localBestIdx);
    SNR_trials_bestMeasured(t) = bestSNR_so_far;
    best_measured_indices(t) = bestID_so_far;
    observed = measuredCounts > 0;
    SNR_trials_bestMeasuredMean(t) = max(measuredRewards(observed)./measuredCounts(observed));
    codewords_scanned_per_trial(t) = sum(measuredCounts);
    unique_codewords_per_trial(t) = nnz(measuredCounts);
    trialTimes(t) = toc(tStart);

    fprintf('Trial %d | Best score %.2f dB | Best measured %.2f dB | Evaluations %d | Unique %d\n', ...
        t,SNR_trials(t),bestSNR_so_far,codewords_scanned_per_trial(t),unique_codewords_per_trial(t));
end

%% === Reporting ===
fprintf('\n[PI-MAB] Avg legacy SNR score over %d trials: %.2f dB\n',N_trials,mean(SNR_trials));
fprintf('90th percentile legacy score: %.2f dB\n',prctile(SNR_trials,90));
fprintf('Avg selected-arm measured SNR (final level): %.2f dB\n',mean(SNR_trials_selectedMeasuredMean));
fprintf('Avg best measured SNR (all levels): %.2f dB\n',mean(SNR_trials_bestMeasured));
fprintf('Avg best empirical arm mean (all levels): %.2f dB\n',mean(SNR_trials_bestMeasuredMean));
fprintf('Average time per trial: %.4f seconds\n',mean(trialTimes));
fprintf('Avg beam evaluations (including repeats): %.2f\n',mean(codewords_scanned_per_trial));
fprintf('Avg unique codewords scanned: %.2f\n',mean(unique_codewords_per_trial));
[bestSNR,bestTrialIdx] = max(SNR_trials);
bestBeam = fullCodebook{best_beam_indices(bestTrialIdx)};
fprintf('Best trial %d | Az %.2f El %.2f | score %.2f dB\n', ...
    bestTrialIdx,bestBeam(1),bestBeam(2),bestSNR);

%% === Save raw data without overwriting prior runs ===
runStamp = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
resultFile = sprintf('PI_based_MAB_refinement_M%d_sigma%g_N%d_ref%d_%s.mat', ...
    maxTrials,sigma_pos,N_trials,enableRefinement,runStamp);
save(resultFile,'SNR_trials','SNR_trials_bestMeasured','SNR_trials_selectedMeasuredMean', ...
    'SNR_trials_bestMeasuredMean','trialTimes','best_beam_indices','best_measured_indices', ...
    'codewords_scanned_per_trial','unique_codewords_per_trial','snr_vs_trial_matrix', ...
    'scanned_codeword_indices','cum_scanned_matrix','cum_unique_matrix','level_history', ...
    'codebook_sizes','active_id_history','refocus_center_ids','rx_positions','phase_coefficients', ...
    'fullCodebook','azGrid','elGrid','sigma_pos','sigma_az','sigma_el','prior_strength', ...
    'avgSNR_prior','maxTrials','N_trials','enableRefinement','refocusSteps','refocusAt', ...
    'fc','txPower','noiseFigure','thermalNoiseDensity','rxInterfDensity','BW','ris', ...
    'txArraySize','txPos','risPos','rxPos_true');
fprintf('Raw data saved to %s\n',resultFile);

%% === Helper Functions ===

function newIDs = refineCodebookIDs(activeIDs,centerID,gridSize,azSteps,elSteps)
    % Use grid indices to avoid floating-point boundary errors.
    [centerEl,centerAz] = ind2sub(gridSize,centerID);
    [elIdx,azIdx] = ind2sub(gridSize,activeIDs);
    keep = abs(azIdx-centerAz) <= azSteps & abs(elIdx-centerEl) <= elSteps;
    newIDs = activeIDs(keep);
    assert(~isempty(newIDs) && ismember(centerID,newIDs),'Invalid refined codebook.');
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

function [az, el] = cart2azel(vec)
    vec = vec / norm(vec);
    az = atan2d(vec(2), vec(1));
    el = asind(vec(3));
end

function q = selectUCB(counts,rewards,total)
    alpha = 2;
    Q = length(counts);
    scores = zeros(Q,1);
    for i=1:Q
        avg = rewards(i)/counts(i);
        conf = sqrt(alpha * log(total+1)/counts(i));
        scores(i) = avg + conf;
    end
    [~,q]=max(scores);
end

% function q = selectUCB(counts, rewards, total_trials)
%     alpha = 2; % Exploration parameter
%     Q = length(counts);
%     scores = zeros(Q,1);
%     for i = 1:Q
%         if counts(i) == 0
%             q = i;
%             return;
%         end
%         avgReward = rewards(i) / counts(i);
%         confidence = sqrt(alpha * log(total_trials + 1) / counts(i));
%         scores(i) = avgReward + confidence;
%     end
%     [~, q] = max(scores);
% end
