"use client";

import { useState, useEffect } from "react";

// --- Types for Metadata ---
interface StatMetrics {
  mean: number;
  std: number;
  min: number;
  max: number;
}

interface Metadata {
  n_samples: number;
  // n_features removed entirely
  feature_stats: Record<string, StatMetrics>;
  target_stats: StatMetrics;
}

interface TrainingSummary {
  training_time: number;
  epochs_trained: number;
  best_val_loss: number;
  test_split_size: number;
  config: {
    layers: number[];
    lr_init: number;
    batch_size: number;
    dropout_rate: number;
    l2factor: number;
    max_epochs?: number;
    max_time?: number;
  };
}
// --------------------------

export default function Home() {
  // File states
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [predictFile, setPredictFile] = useState<File | null>(null);

  // Split rates
  const [splitRates, setSplitRates] = useState({
    validation_size: 0.2,
    test_size: 0.05
  });

  // Manual Input State
  const [manualInputs, setManualInputs] = useState<string[]>(["0", "0", "0", "0", "0"]);

  // Layer configuration
  // UPDATED: Default neurons set to 64
  const [numLayers, setNumLayers] = useState<number>(2);
  const [layerSizes, setLayerSizes] = useState<(number | string)[]>([64, 64]);
  const [configuringLayers, setConfiguringLayers] = useState<boolean>(false);

  // Hyperparameters
  const [hyperparams, setHyperparams] = useState<{
    lr_init: number | string;
    max_epochs: number | string;
    batch_size: number | string;
    dropout_rate: number | string;
    l2factor: number | string;
  }>({
    lr_init: 0.005,
    max_epochs: 1000,
    batch_size: 128,
    dropout_rate: 0.05,
    l2factor: 0.0001
  });

  // Toggle states
  const [toggles, setToggles] = useState({
    useTimeLimit: true,
    useLRScheduler: true,
    useEarlyStop: true,
    useDropout: false,  // NEW
    useL2: true,        // NEW
    useRandomSeed: false // NEW
  });

  // Seed state
  const [seed, setSeed] = useState<number | string>(1);

  // Optional hyperparameters
  const [optionalParams, setOptionalParams] = useState<{
    max_time: number | string;
    lr_patience: number | string;
    lr_decrease: number | string;
    terminate_patience: number | string;
  }>({
    max_time: 60,
    lr_patience: 50,
    lr_decrease: 0.5,
    terminate_patience: 150
  });

  // Training countdown
  const [trainingTimeLeft, setTrainingTimeLeft] = useState<number | null>(null);

  // Status states
  const [uploadMessage, setUploadMessage] = useState<string>("");
  const [trainMessage, setTrainMessage] = useState<string>("");

  // Metadata State
  const [metadata, setMetadata] = useState<Metadata | null>(null);

  const [predictions, setPredictions] = useState<number[]>([]);
  const [xValues, setXValues] = useState<number[][]>([]);
  const [yActual, setYActual] = useState<number[]>([]);
  const [testLoss, setTestLoss] = useState<number | null>(null);
  const [predictionSource, setPredictionSource] = useState<string>("");
  const [lastTrainedTestSize, setLastTrainedTestSize] = useState<number>(0);
  const [showTestPredictions, setShowTestPredictions] = useState<boolean>(false);

  // Separate state for manual predictions
  const [manualPrediction, setManualPrediction] = useState<number | null>(null);

  // Separate state for uploaded data predictions
  const [uploadedPredictions, setUploadedPredictions] = useState<number[]>([]);
  const [uploadedXValues, setUploadedXValues] = useState<number[][]>([]);
  const [uploadedYActual, setUploadedYActual] = useState<number[]>([]);
  const [uploadedMSE, setUploadedMSE] = useState<number | null>(null);
  const [showUploadedPredictions, setShowUploadedPredictions] = useState<boolean>(false);

  // Plot state
  const [plots, setPlots] = useState<{ loss_lr: string; loss: string; lr: string } | null>(null);
  const [showLossPlot, setShowLossPlot] = useState<boolean>(true);
  const [showLRPlot, setShowLRPlot] = useState<boolean>(true);

  // Training Summary State
  const [trainingSummary, setTrainingSummary] = useState<TrainingSummary | null>(null);
  const [showTrainingSummary, setShowTrainingSummary] = useState<boolean>(false);




  // UI states
  const [error, setError] = useState<string>("");
  const [loading, setLoading] = useState({
    upload: false,
    train: false,
    predict: false
  });

  // Step tracking
  const [dataUploaded, setDataUploaded] = useState<boolean>(false);
  const [modelTrained, setModelTrained] = useState<boolean>(false);
  const [showHyperparams, setShowHyperparams] = useState<boolean>(false);
  const [showSplitRates, setShowSplitRates] = useState<boolean>(false);

  // Countdown timer effect
  useEffect(() => {
    if (trainingTimeLeft !== null && trainingTimeLeft > 0 && loading.train) {
      const timer = setTimeout(() => {
        setTrainingTimeLeft(trainingTimeLeft - 1);
      }, 1000);
      return () => clearTimeout(timer);
    }
  }, [trainingTimeLeft, loading.train]);

  const handleUploadFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setUploadFile(e.target.files[0]);
      setError("");
    }
  };

  const handlePredictFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setPredictFile(e.target.files[0]);
      setError("");
    }
  };

  const handleManualInputChange = (index: number, value: string) => {
    const newInputs = [...manualInputs];
    newInputs[index] = value;
    setManualInputs(newInputs);
  };

  const handleHyperparamChange = (key: string, value: string) => {
    if (value === "") {
      setHyperparams({ ...hyperparams, [key]: "" });
      return;
    }
    const num = parseFloat(value);
    setHyperparams({ ...hyperparams, [key]: isNaN(num) ? value : num });
  };

  const handleOptionalParamChange = (key: string, value: string) => {
    if (value === "") {
      setOptionalParams({ ...optionalParams, [key]: "" });
      return;
    }
    const num = parseFloat(value);
    setOptionalParams({ ...optionalParams, [key]: isNaN(num) ? value : num });
  };

  const handleSplitRateChange = (key: string, value: number) => {
    setSplitRates({ ...splitRates, [key]: value });
  };

  const handleToggleChange = (key: string, value: boolean) => {
    setToggles({ ...toggles, [key]: value });
  };

  const handleSeedChange = (value: string) => {
    if (value === "") {
      setSeed("");
      return;
    }
    // Enforce digits only
    if (!/^\d+$/.test(value)) return;

    const num = parseInt(value, 10);
    setSeed(isNaN(num) ? value : num);
  };

  const handleLayerSizeChange = (index: number, value: string) => {
    // Allow empty string (user deleted everything)
    if (value === "") {
      const newSizes = [...layerSizes];
      newSizes[index] = "";
      setLayerSizes(newSizes);
      return;
    }

    // Enforce max 3 characters
    if (value.length > 3) return;

    // Enforce digits only
    if (!/^\d+$/.test(value)) return;

    const newSizes = [...layerSizes];
    newSizes[index] = parseInt(value, 10); // Store as number if valid digit string
    setLayerSizes(newSizes);
  };

  const handleNumLayersChange = (newNum: number) => {
    const currentNum = layerSizes.length;
    if (newNum > currentNum) {
      // Add new layers with default value of 64
      const newLayers = Array(newNum - currentNum).fill(64);
      setLayerSizes([...layerSizes, ...newLayers]);
    } else if (newNum < currentNum) {
      // Remove layers from the end
      setLayerSizes(layerSizes.slice(0, newNum));
    }
    setNumLayers(newNum);
  };

  const handleUpload = async () => {
    if (!uploadFile) {
      setError("Please select a file first.");
      return;
    }

    setLoading({ ...loading, upload: true });
    setError("");
    setMetadata(null);

    const formData = new FormData();
    formData.append("file", uploadFile);

    try {
      const res = await fetch("http://localhost:8000/upload", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      setUploadMessage(data.message);

      if (data.metadata) {
        setMetadata(data.metadata);
      }

      setDataUploaded(true);
      setModelTrained(false);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading({ ...loading, upload: false });
    }
  };

  const handleTrain = async () => {
    if (!dataUploaded) {
      setError("Please upload data first.");
      return;
    }

    // Validate Layer Sizes
    const validLayerSizes = layerSizes.every(size => {
      if (typeof size !== 'number') return false;
      return size >= 1 && size <= 512;
    });

    if (!validLayerSizes) {
      setError("All layers must have between 1 and 512 neurons.");
      return;
    }

    // Validate Hyperparameters
    if (hyperparams.lr_init === "" || typeof hyperparams.lr_init !== 'number' || hyperparams.lr_init <= 0) {
      setError("Learning rate must be greater than 0.");
      return;
    }

    if (hyperparams.max_epochs === "" || typeof hyperparams.max_epochs !== 'number' || hyperparams.max_epochs <= 0 || !Number.isInteger(hyperparams.max_epochs)) {
      setError("Max epochs must be a positive integer.");
      return;
    }

    if (hyperparams.batch_size === "" || typeof hyperparams.batch_size !== 'number' || hyperparams.batch_size <= 0 || !Number.isInteger(hyperparams.batch_size)) {
      setError("Batch size must be a positive integer.");
      return;
    }

    if (toggles.useDropout) {
      if (hyperparams.dropout_rate === "" || typeof hyperparams.dropout_rate !== 'number' || hyperparams.dropout_rate < 0 || hyperparams.dropout_rate >= 1) {
        setError("Dropout rate must be between 0 and 1.");
        return;
      }
    }

    if (toggles.useL2) {
      if (hyperparams.l2factor === "" || typeof hyperparams.l2factor !== 'number' || hyperparams.l2factor < 0) {
        setError("L2 regularization factor must be non-negative.");
        return;
      }
    }

    // Validate Optional Parameters
    if (toggles.useTimeLimit) {
      if (optionalParams.max_time === "" || typeof optionalParams.max_time !== 'number' || optionalParams.max_time <= 0) {
        setError("Max time must be greater than 0 seconds.");
        return;
      }
    }

    if (toggles.useLRScheduler) {
      if (optionalParams.lr_patience === "" || typeof optionalParams.lr_patience !== 'number' || optionalParams.lr_patience <= 0) {
        setError("LR patience must be greater than 0.");
        return;
      }
      if (optionalParams.lr_decrease === "" || typeof optionalParams.lr_decrease !== 'number' || optionalParams.lr_decrease <= 0 || optionalParams.lr_decrease >= 1) {
        setError("LR decrease factor must be between 0 and 1.");
        return;
      }
    }

    if (toggles.useEarlyStop) {
      if (optionalParams.terminate_patience === "" || typeof optionalParams.terminate_patience !== 'number' || optionalParams.terminate_patience <= 0) {
        setError("Early stop patience must be greater than 0.");
        return;
      }
    }

    if (!toggles.useRandomSeed) {
      if (seed === "" || typeof seed !== 'number' || !Number.isInteger(seed)) {
        setError("Seed must be an integer.");
        return;
      }
    }

    setLoading({ ...loading, train: true });
    setError("");
    // Clear all predictions when starting new training
    setPredictions([]);
    setXValues([]);
    setYActual([]);
    setTestLoss(null);
    setManualPrediction(null);
    setUploadedPredictions([]);
    setUploadedXValues([]);
    setUploadedYActual([]);
    setUploadedMSE(null);
    setShowUploadedPredictions(false);
    setShowTestPredictions(false); // Clear test predictions visibility
    setTrainingSummary(null);
    setShowTrainingSummary(false);
    setTrainMessage(""); // Clear training message when retraining

    if (toggles.useTimeLimit) {
      // We already validated max_time is a number > 0 above
      setTrainingTimeLeft(optionalParams.max_time as number);
    }

    try {
      const trainConfig: any = {
        layers: layerSizes,
        lr_init: hyperparams.lr_init,
        max_epochs: hyperparams.max_epochs,
        batch_size: hyperparams.batch_size,
        // UPDATED: Handle logic for Dropout and L2 toggles
        dropout_rate: toggles.useDropout ? hyperparams.dropout_rate : 0,
        l2factor: toggles.useL2 ? hyperparams.l2factor : 0,
        validation_size: splitRates.validation_size,
        test_size: splitRates.test_size,
        // UPDATED: Send null for optional params if disabled
        max_time: toggles.useTimeLimit ? optionalParams.max_time : null,
        lr_patience: toggles.useLRScheduler ? optionalParams.lr_patience : null,
        lr_decrease: toggles.useLRScheduler ? optionalParams.lr_decrease : null,
        terminate_patience: toggles.useEarlyStop ? optionalParams.terminate_patience : null,
        seed: toggles.useRandomSeed ? null : seed
      };

      const res = await fetch("http://localhost:8000/train", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(trainConfig),
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Training failed");
      }

      setTrainMessage(data.message);
      setModelTrained(true);
      setTrainingTimeLeft(null);
      setLastTrainedTestSize(splitRates.test_size);

      // Store training summary from response (but don't auto-show it)
      if (data.summary) {
        setTrainingSummary(data.summary);
        setShowTrainingSummary(false); // Don't auto-show, let user click button
      }

      if (data.plots) {
        setPlots(data.plots);
      }

      // --- UPDATED: Automatically predict on test split if it exists ---
      if (splitRates.test_size > 0) {
        setLoading(prev => ({ ...prev, predict: true })); // Set predict loading state locally without triggering re-render loop

        const predictRes = await fetch("http://localhost:8000/predict", {
          method: "POST",
        });

        const predictData = await predictRes.json();

        if (predictRes.ok) {
          setPredictions(predictData.predictions);
          setPredictionSource("test_split");
          if (predictData.x_values !== undefined) {
            setXValues(predictData.x_values);
          }
          if (predictData.y_actual !== undefined) {
            setYActual(predictData.y_actual);
          }
          if (predictData.test_loss !== undefined) {
            setTestLoss(predictData.test_loss);
          }
        }
        // We don't throw here if prediction fails, just let the training success stand
        setLoading(prev => ({ ...prev, predict: false }));
      }
      // ----------------------------------------------------------------

    } catch (err: any) {
      setError(err.message);
      setTrainingTimeLeft(null);
    } finally {
      setLoading({ ...loading, train: false });
    }
  };

  const handleManualPredict = async () => {
    if (!modelTrained) {
      setError("Please train the model first.");
      return;
    }

    setLoading({ ...loading, predict: true });
    setError("");
    // Don't clear test split predictions when doing manual input
    setShowUploadedPredictions(false); // Hide uploaded predictions when doing manual
    setShowTestPredictions(false); // Hide test predictions when doing manual

    try {
      const numericInputs = manualInputs.map(val => parseFloat(val));
      if (numericInputs.some(isNaN)) {
        throw new Error("All manual inputs must be valid numbers");
      }

      const formData = new FormData();
      formData.append("manual_input", JSON.stringify(numericInputs));

      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Prediction failed");
      }

      // Store manual prediction separately
      setManualPrediction(data.predictions[0]);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading({ ...loading, predict: false });
    }
  };

  const handlePredict = async (useTestData: boolean) => {
    if (!modelTrained) {
      setError("Please train the model first.");
      return;
    }

    if (useTestData && splitRates.test_size === 0) {
      setError("Cannot predict on test split when test size is 0%.");
      return;
    }

    if (!useTestData && !predictFile) {
      setError("Please select a file for prediction.");
      return;
    }

    setLoading({ ...loading, predict: true });
    setError("");
    // Don't clear test split predictions when uploading new data
    setUploadedPredictions([]); // Clear previous uploaded predictions
    setUploadedXValues([]);
    setUploadedMSE(null);
    setShowUploadedPredictions(false);
    setShowTestPredictions(false); // Hide test predictions when doing new data upload

    try {
      let res;

      if (useTestData) {
        res = await fetch("http://localhost:8000/predict", {
          method: "POST",
        });
      } else {
        const formData = new FormData();
        formData.append("file", predictFile!);

        res = await fetch("http://localhost:8000/predict", {
          method: "POST",
          body: formData,
        });
      }

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Prediction failed");
      }

      // Store uploaded data predictions separately
      setUploadedPredictions(data.predictions);
      // setPredictionSource(data.source); // This is for the main predictions state
      if (data.x_values !== undefined) {
        setUploadedXValues(data.x_values);
      }
      if (data.y_actual !== undefined) {
        setUploadedYActual(data.y_actual);
      }
      if (data.test_loss !== undefined) {
        setUploadedMSE(data.test_loss);
      }
      setShowUploadedPredictions(true); // Show uploaded predictions after successful prediction
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading({ ...loading, predict: false });
    }
  };

  return (
    <main className="flex min-h-screen flex-col items-center justify-center p-8 bg-gray-900 text-white">
      <div className="z-10 max-w-6xl w-full font-mono text-sm">

        <h1 className="text-4xl font-bold text-blue-500 text-center mb-8">
          Neural Network Interpolator
        </h1>

        {error && (
          <div className="mb-6 p-4 bg-red-900/50 border border-red-500 rounded-md">
            <p className="text-red-300 font-bold">Error: {error}</p>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">

          {/* STEP 1: UPLOAD */}
          <div className="bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700">
            <h2 className="text-xl font-bold text-green-400 mb-4">
              Step 1: Upload Data
            </h2>

            <label className="block mb-2 text-sm font-medium text-gray-300">
              Training data (.pkl)
            </label>
            <input
              type="file"
              accept=".pkl"
              onChange={handleUploadFileChange}
              className="block w-full text-sm text-gray-400 mb-4
                file:mr-4 file:py-2 file:px-4
                file:rounded-full file:border-0
                file:text-sm file:font-semibold
                file:bg-blue-600 file:text-white
                hover:file:bg-blue-700
                cursor-pointer"
            />

            <button
              onClick={handleUpload}
              disabled={loading.upload || !uploadFile}
              className={`w-full py-3 px-4 rounded-lg font-bold transition-colors ${loading.upload || !uploadFile
                ? "bg-gray-600 cursor-not-allowed"
                : "bg-green-500 hover:bg-green-600 text-white"
                }`}
            >
              {loading.upload ? "Uploading..." : "Upload"}
            </button>

            {uploadMessage && (
              <div className="mt-4 p-3 bg-green-900/50 border border-green-500 rounded-md">
                <p className="text-green-300 text-sm">✓ {uploadMessage}</p>
              </div>
            )}

            {/* Metadata Visualization */}
            {metadata && (
              <div className="mt-4 border-t border-gray-600 pt-3">
                <details className="group">
                  <summary className="cursor-pointer list-none flex justify-between items-center text-green-300 font-bold hover:text-green-200">
                    <span>Data Statistics</span>
                    <span className="text-xs group-open:rotate-180 transition-transform">▼</span>
                  </summary>

                  <div className="mt-3 text-xs space-y-3 bg-gray-900/50 p-3 rounded-md">
                    <div className="border-b border-gray-700 pb-2">
                      <span className="text-gray-400 block">Samples</span>
                      <span className="text-white font-mono">{metadata.n_samples}</span>
                    </div>

                    <div className="border-b border-gray-700 pb-2">
                      <span className="text-green-400 font-bold block mb-1">Target (Y)</span>
                      <div className="grid grid-cols-2 gap-1">
                        <div className="flex justify-between">
                          <span className="text-gray-500">Mean:</span>
                          <span className="text-gray-300">{metadata.target_stats.mean.toFixed(2)}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-500">Std:</span>
                          <span className="text-gray-300">{metadata.target_stats.std.toFixed(2)}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-500">Min:</span>
                          <span className="text-gray-300">{metadata.target_stats.min.toFixed(2)}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-gray-500">Max:</span>
                          <span className="text-gray-300">{metadata.target_stats.max.toFixed(2)}</span>
                        </div>
                      </div>
                    </div>

                    <div>
                      <span className="text-green-400 font-bold block mb-1">Features (X)</span>
                      <div className="max-h-32 overflow-y-auto pr-1 space-y-2">
                        {Object.entries(metadata.feature_stats).map(([key, stats]) => (
                          <div key={key} className="bg-gray-800 p-2 rounded">
                            <span className="text-gray-300 font-bold block mb-1 border-b border-gray-600">{key}</span>
                            <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[10px]">
                              <span className="text-gray-500">Mean: {stats.mean.toFixed(2)}</span>
                              <span className="text-gray-500">Std: {stats.std.toFixed(2)}</span>
                              <span className="text-gray-500">Min: {stats.min.toFixed(2)}</span>
                              <span className="text-gray-500">Max: {stats.max.toFixed(2)}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </details>
              </div>
            )}

          </div>

          {/* STEP 2: TRAIN */}
          <div className="bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700">
            <h2 className="text-xl font-bold text-yellow-400 mb-4">
              Step 2: Train Model
            </h2>

            {/* Training countdown */}
            {loading.train && trainingTimeLeft !== null && (
              <div className="mb-4 p-3 bg-yellow-900/50 border border-yellow-500 rounded-md">
                <p className="text-yellow-300 text-sm text-center font-bold">
                  ⏱️ Max. time remaining: {trainingTimeLeft}s
                </p>
              </div>
            )}

            <button
              onClick={() => setShowSplitRates(!showSplitRates)}
              className="w-full mb-2 py-2 px-4 bg-gray-700 hover:bg-gray-600 rounded-lg text-sm transition-colors"
            >
              {showSplitRates ? "Hide" : "Configure"} Data Split Settings
            </button>

            {showSplitRates && (
              <div className="mb-4 p-4 bg-gray-700 rounded-lg space-y-3">
                <div>
                  <label className="block text-xs text-gray-400 mb-1">
                    Validation Split: {(splitRates.validation_size * 100).toFixed(0)}%
                  </label>
                  <input
                    type="range"
                    min="0.05"
                    max="0.4"
                    step="0.05"
                    value={splitRates.validation_size}
                    onChange={(e) => handleSplitRateChange("validation_size", parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div>
                  <label className="block text-xs text-gray-400 mb-1">
                    Test Split: {(splitRates.test_size * 100).toFixed(0)}%
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="0.4"
                    step="0.05"
                    value={splitRates.test_size}
                    onChange={(e) => handleSplitRateChange("test_size", parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>

                <p className="text-xs text-gray-500">
                  Train: {((1 - splitRates.validation_size - splitRates.test_size) * 100).toFixed(0)}%
                </p>
              </div>
            )}

            <button
              onClick={() => setShowHyperparams(!showHyperparams)}
              className="w-full mb-4 py-2 px-4 bg-gray-700 hover:bg-gray-600 rounded-lg text-sm transition-colors"
            >
              {showHyperparams ? "Hide" : "Configure"} Hyperparameters
            </button>

            {/* Hyperparameters Panel (Reordered) */}
            {showHyperparams && (
              <div className="mb-4 p-4 bg-gray-700 rounded-lg space-y-3 max-h-96 overflow-y-auto">

                {/* 1. Layers (Architecture) */}
                <div className="border-b border-gray-600 pb-3">
                  <label className="block text-xs text-gray-400 mb-2 font-bold">1. Network Architecture</label>

                  <div className="space-y-2">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">1. Number of Layers (Current: {layerSizes.join(", ")})</label>
                      <input
                        type="number"
                        min="1"
                        max="10"
                        value={numLayers}
                        onChange={(e) => handleNumLayersChange(parseInt(e.target.value))}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                      />

                      <button
                        onClick={() => setConfiguringLayers(!configuringLayers)}
                        className="w-full mt-2 py-1.5 px-3 bg-gray-600 hover:bg-gray-500 rounded text-xs font-semibold transition-colors"
                      >
                        {configuringLayers ? "Hide Layer Sizes" : "Configure Layer Sizes"}
                      </button>

                      {configuringLayers && (
                        <div className="mt-3 space-y-2">
                          {layerSizes.map((size, idx) => (
                            <div key={idx}>
                              <label className="block text-xs text-gray-400 mb-1">Layer {idx + 1} Size (Max 512)</label>
                              <input
                                type="text"
                                inputMode="numeric"
                                value={size}
                                onChange={(e) => handleLayerSizeChange(idx, e.target.value)}
                                className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                                placeholder="64"
                              />
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* 2. Learning Rate */}
                <div>
                  <label className="block text-xs text-gray-400 mb-1">2. Learning Rate</label>
                  <input
                    type="number"
                    step="0.001"
                    value={hyperparams.lr_init}
                    onChange={(e) => handleHyperparamChange("lr_init", e.target.value)}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                  />
                </div>

                {/* 3. Max Iterations */}
                <div>
                  <label className="block text-xs text-gray-400 mb-1">3. Max Iterations (Epochs)</label>
                  <input
                    type="number"
                    value={hyperparams.max_epochs}
                    onChange={(e) => handleHyperparamChange("max_epochs", e.target.value)}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                  />
                </div>

                {/* 4. Batch Size */}
                <div>
                  <label className="block text-xs text-gray-400 mb-1">4. Batch Size</label>
                  <input
                    type="number"
                    value={hyperparams.batch_size}
                    onChange={(e) => handleHyperparamChange("batch_size", e.target.value)}
                    className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                  />
                </div>

                {/* 5. Dropout */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">5. Dropout</label>
                    <input
                      type="checkbox"
                      checked={toggles.useDropout}
                      onChange={(e) => handleToggleChange("useDropout", e.target.checked)}
                      className="w-4 h-4"
                    />
                  </div>
                  {toggles.useDropout && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">
                        Rate: {typeof hyperparams.dropout_rate === 'number' ? hyperparams.dropout_rate.toFixed(2) : hyperparams.dropout_rate}
                      </label>
                      <input
                        type="range"
                        min="0"
                        max="0.5"
                        step="0.05"
                        value={hyperparams.dropout_rate}
                        onChange={(e) => handleHyperparamChange("dropout_rate", e.target.value)}
                        className="w-full"
                      />
                    </div>
                  )}
                </div>

                {/* 6. L2 Regularization */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">6. L2 Regularization</label>
                    <input
                      type="checkbox"
                      checked={toggles.useL2}
                      onChange={(e) => handleToggleChange("useL2", e.target.checked)}
                      className="w-4 h-4"
                    />
                  </div>
                  {toggles.useL2 && (
                    <input
                      type="number"
                      step="0.0001"
                      value={hyperparams.l2factor}
                      onChange={(e) => handleHyperparamChange("l2factor", e.target.value)}
                      className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                    />
                  )}
                </div>

                {/* 7. LR Scheduler */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">7. Learning Rate Scheduler</label>
                    <input
                      type="checkbox"
                      checked={toggles.useLRScheduler}
                      onChange={(e) => handleToggleChange("useLRScheduler", e.target.checked)}
                      className="w-4 h-4"
                    />
                  </div>
                  {toggles.useLRScheduler && (
                    <div className="space-y-2">
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">LR Patience</label>
                        <input
                          type="number"
                          value={optionalParams.lr_patience}
                          onChange={(e) => handleOptionalParamChange("lr_patience", e.target.value)}
                          className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                        />
                      </div>
                      <div>
                        <label className="block text-xs text-gray-400 mb-1">
                          LR Decrease Factor: {typeof optionalParams.lr_decrease === 'number' ? optionalParams.lr_decrease.toFixed(2) : optionalParams.lr_decrease}
                        </label>
                        <input
                          type="range"
                          min="0.1"
                          max="0.9"
                          step="0.1"
                          value={optionalParams.lr_decrease}
                          onChange={(e) => handleOptionalParamChange("lr_decrease", e.target.value)}
                          className="w-full"
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* 8. Early Stopping */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">8. Early Stopping</label>
                    <input
                      type="checkbox"
                      checked={toggles.useEarlyStop}
                      onChange={(e) => handleToggleChange("useEarlyStop", e.target.checked)}
                      className="w-4 h-4"
                    />
                  </div>
                  {toggles.useEarlyStop && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Early Stop Patience</label>
                      <input
                        type="number"
                        value={optionalParams.terminate_patience}
                        onChange={(e) => handleOptionalParamChange("terminate_patience", e.target.value)}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                      />
                    </div>
                  )}
                </div>

                {/* 9. Time Limit */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">9. Time Limit</label>
                    <input
                      type="checkbox"
                      checked={toggles.useTimeLimit}
                      onChange={(e) => handleToggleChange("useTimeLimit", e.target.checked)}
                      className="w-4 h-4"
                    />
                  </div>
                  {toggles.useTimeLimit && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Max Time (seconds)</label>
                      <input
                        type="number"
                        value={optionalParams.max_time}
                        onChange={(e) => handleOptionalParamChange("max_time", e.target.value)}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                      />
                    </div>
                  )}
                </div>

                {/* 10. Random Seed */}
                <div className="border-t border-gray-600 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs text-gray-400 font-bold">10. Random Seed</label>
                    <div className="flex items-center space-x-2">
                      <span className="text-xs text-gray-500">Random</span>
                      <input
                        type="checkbox"
                        checked={toggles.useRandomSeed}
                        onChange={(e) => handleToggleChange("useRandomSeed", e.target.checked)}
                        className="w-4 h-4"
                      />
                    </div>
                  </div>
                  {!toggles.useRandomSeed && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Seed Value</label>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={seed}
                        onChange={(e) => handleSeedChange(e.target.value)}
                        className="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded text-white text-xs"
                      />
                    </div>
                  )}
                </div>

              </div>
            )}

            <button
              onClick={handleTrain}
              disabled={loading.train || !dataUploaded}
              className={`w-full py-3 px-4 rounded-lg font-bold transition-colors ${loading.train || !dataUploaded
                ? "bg-gray-600 cursor-not-allowed"
                : "bg-yellow-500 hover:bg-yellow-600 text-black"
                }`}
            >
              {loading.train ? "Training..." : modelTrained ? "Retrain Model" : "Train Model"}
            </button>

            {trainMessage && (
              <div className="mt-4 p-3 bg-yellow-900/50 border border-yellow-500 rounded-md">
                <p className="text-yellow-300 text-sm">✓ {trainMessage}</p>
              </div>
            )}

            {/* Training Summary Button */}
            {modelTrained && trainingSummary && (
              <div className="mt-4">
                <button
                  onClick={() => {
                    setShowTrainingSummary(!showTrainingSummary);
                    if (!showTrainingSummary) {
                      setTimeout(() => {
                        document.getElementById('training-summary-section')?.scrollIntoView({ behavior: 'smooth' });
                      }, 100);
                    }
                  }}
                  className="w-full py-1.5 px-3 bg-gray-700 hover:bg-gray-600 rounded text-xs font-semibold transition-colors"
                >
                  {showTrainingSummary ? "Hide" : "View"} Training Summary
                </button>
              </div>
            )}
          </div>

          {/* STEP 3: PREDICT */}
          <div className="bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700">
            <h2 className="text-xl font-bold text-purple-400 mb-4">
              Step 3: Predict
            </h2>

            {/* Test Split Section */}
            {modelTrained && lastTrainedTestSize === 0 && (
              <div className="mb-4 p-3 bg-gray-700 border border-gray-600 rounded-md">
                <p className="text-gray-300 text-sm text-center">No test split available</p>
              </div>
            )}

            {modelTrained && lastTrainedTestSize > 0 && testLoss !== null && predictionSource === "test_split" && (
              <div className="mb-4">
                <h3 className="text-sm font-semibold text-gray-300 mb-2">Test Split Prediction</h3>
                <div className="p-3 bg-blue-900/50 border border-blue-500 rounded-md mb-2">
                  <p className="text-blue-300 text-center">
                    <span className="font-bold">MSE:</span> {testLoss.toFixed(6)}
                  </p>
                </div>
                <button
                  onClick={() => {
                    setShowTestPredictions(!showTestPredictions);
                    if (!showTestPredictions) {
                      setTimeout(() => {
                        document.getElementById('test-predictions-section')?.scrollIntoView({ behavior: 'smooth' });
                      }, 100);
                    }
                  }}
                  disabled={loading.train}
                  className={`w-full py-1.5 px-3 rounded text-xs font-semibold transition-colors ${loading.train
                    ? "bg-gray-600 cursor-not-allowed"
                    : "bg-gray-700 hover:bg-gray-600"
                    }`}
                >
                  {showTestPredictions ? "Hide" : "View"} Test Predictions
                </button>
              </div>
            )}

            {/* Only show border if test split section is present */}
            <div className={`${modelTrained && lastTrainedTestSize > 0 ? 'border-t border-gray-600 pt-4' : ''} space-y-4`}>
              {/* Manual Input Section */}
              <div>
                <label className="block mb-2 text-sm font-medium text-gray-300">
                  Manual Input (5 values)
                </label>
                <div className="grid grid-cols-5 gap-2 mb-2">
                  {manualInputs.map((val, idx) => (
                    <div key={idx}>
                      <label className="block text-[10px] text-gray-500 text-center mb-1">x{idx + 1}</label>
                      <input
                        type="number"
                        value={val}
                        onChange={(e) => handleManualInputChange(idx, e.target.value)}
                        className="w-full px-2 py-2 text-center bg-gray-700 border border-gray-600 rounded text-white text-sm [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
                      />
                    </div>
                  ))}
                </div>
                <button
                  onClick={handleManualPredict}
                  disabled={loading.predict || loading.train || !modelTrained}
                  className={`w-full py-2 px-4 rounded-lg font-bold text-sm transition-colors ${loading.predict || loading.train || !modelTrained
                    ? "bg-gray-600 cursor-not-allowed"
                    : "bg-purple-500 hover:bg-purple-600 text-white"
                    }`}
                >
                  Predict on Manual Input
                </button>

                {/* Display manual prediction immediately below */}
                {manualPrediction !== null && (
                  <div className="mt-3 p-3 bg-purple-900/50 border border-purple-500 rounded-md">
                    <p className="text-purple-300 text-center">
                      <span className="font-bold">Prediction:</span> <span className="font-mono text-lg">{manualPrediction.toFixed(6)}</span>
                    </p>
                  </div>
                )}
              </div>

              <div className="border-t border-gray-600 pt-4">
                <label className="block mb-2 text-sm font-medium text-gray-300">
                  Upload new data (.pkl)
                </label>
                <input
                  type="file"
                  accept=".pkl"
                  onChange={handlePredictFileChange}
                  className="block w-full text-sm text-gray-400 mb-3
                    file:mr-4 file:py-2 file:px-4
                    file:rounded-full file:border-0
                    file:text-sm file:font-semibold
                    file:bg-blue-600 file:text-white
                    hover:file:bg-blue-700
                    cursor-pointer"
                />

                <button
                  onClick={() => handlePredict(false)}
                  disabled={loading.predict || loading.train || !modelTrained || !predictFile}
                  className={`w-full py-2 px-4 rounded-lg font-bold text-sm transition-colors ${loading.predict || loading.train || !modelTrained || !predictFile
                    ? "bg-gray-600 cursor-not-allowed"
                    : "bg-purple-500 hover:bg-purple-600 text-white"
                    }`}
                >
                  {loading.predict ? "Predicting..." : "Predict on New Data"}
                </button>

                {/* Display uploaded MSE immediately below */}
                {uploadedMSE !== null && (
                  <div className="mt-3 p-3 bg-blue-900/50 border border-blue-500 rounded-md">
                    <p className="text-blue-300 text-center">
                      <span className="font-bold">MSE:</span> {uploadedMSE.toFixed(6)}
                    </p>
                  </div>
                )}

                {/* Button to view uploaded predictions */}
                {uploadedPredictions.length > 0 && (
                  <div className="mt-4">
                    <button
                      onClick={() => {
                        setShowUploadedPredictions(!showUploadedPredictions);
                        if (!showUploadedPredictions) {
                          setTimeout(() => {
                            document.getElementById('uploaded-predictions-section')?.scrollIntoView({ behavior: 'smooth' });
                          }, 100);
                        }
                      }}
                      className="w-full py-1.5 px-3 bg-gray-700 hover:bg-gray-600 rounded text-xs font-semibold transition-colors"
                    >
                      {showUploadedPredictions ? "Hide" : "View"} Uploaded Data Predictions
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* RESULTS DISPLAY */}
        {/* Test Split Predictions */}
        {showTestPredictions && predictions.length > 0 && predictionSource === "test_split" && (
          <div id="test-predictions-section" className="mt-6 bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700">
            <h2 className="text-2xl font-bold text-blue-400 mb-4">
              Test Split Predictions
            </h2>

            {testLoss !== null && (
              <div className="mb-4 p-3 bg-blue-900/50 border border-blue-500 rounded-md">
                <p className="text-blue-300">
                  <span className="font-bold">MSE:</span> {testLoss.toFixed(6)}
                </p>
              </div>
            )}

            <div className="max-h-96 overflow-y-auto">
              <table className="w-full text-sm">
                <thead className="bg-gray-700 sticky top-0">
                  <tr>
                    <th className="px-4 py-2 text-left">Index</th>
                    {xValues.length > 0 && xValues[0] && (
                      <>
                        {xValues[0].map((_, idx) => (
                          <th key={idx} className="px-4 py-2 text-left">x{idx + 1}</th>
                        ))}
                      </>
                    )}
                    <th className="px-4 py-2 text-left">Actual y</th>
                    <th className="px-4 py-2 text-left">Prediction</th>
                  </tr>
                </thead>
                <tbody>
                  {predictions.map((pred, idx) => (
                    <tr key={idx} className="border-b border-gray-700 hover:bg-gray-750">
                      <td className="px-4 py-2">{idx}</td>
                      {xValues[idx] && xValues[idx].map((xVal, xIdx) => (
                        <td key={xIdx} className="px-4 py-2 font-mono text-xs">{xVal.toFixed(4)}</td>
                      ))}
                      <td className="px-4 py-2 font-mono text-yellow-400">{yActual[idx]?.toFixed(6) || 'N/A'}</td>
                      <td className="px-4 py-2 font-mono">{pred.toFixed(6)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="mt-4 text-gray-400 text-sm">
              Total predictions: {predictions.length}
            </p>
          </div>
        )}

        {/* Uploaded Data Predictions */}
        {showUploadedPredictions && uploadedPredictions.length > 0 && (
          <div id="uploaded-predictions-section" className="mt-6 bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700">
            <h2 className="text-2xl font-bold text-blue-400 mb-4">
              Uploaded Data Predictions
            </h2>

            {uploadedMSE !== null && (
              <div className="mb-4 p-3 bg-blue-900/50 border border-blue-500 rounded-md">
                <p className="text-blue-300">
                  <span className="font-bold">MSE:</span> {uploadedMSE.toFixed(6)}
                </p>
              </div>
            )}

            <div className="max-h-96 overflow-y-auto">
              <table className="w-full text-sm">
                <thead className="bg-gray-700 sticky top-0">
                  <tr>
                    <th className="px-4 py-2 text-left">Index</th>
                    {uploadedXValues.length > 0 && uploadedXValues[0] && (
                      <>
                        {uploadedXValues[0].map((_, idx) => (
                          <th key={idx} className="px-4 py-2 text-left">x{idx + 1}</th>
                        ))}
                      </>
                    )}
                    <th className="px-4 py-2 text-left">Actual y</th>
                    <th className="px-4 py-2 text-left">Prediction</th>
                  </tr>
                </thead>
                <tbody>
                  {uploadedPredictions.map((pred, idx) => (
                    <tr key={idx} className="border-b border-gray-700 hover:bg-gray-750">
                      <td className="px-4 py-2">{idx}</td>
                      {uploadedXValues[idx] && uploadedXValues[idx].map((xVal, xIdx) => (
                        <td key={xIdx} className="px-4 py-2 font-mono text-xs">{xVal.toFixed(4)}</td>
                      ))}
                      <td className="px-4 py-2 font-mono text-yellow-400">{uploadedYActual[idx]?.toFixed(6) || 'N/A'}</td>
                      <td className="px-4 py-2 font-mono">{pred.toFixed(6)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="mt-4 text-gray-400 text-sm">
              Total predictions: {uploadedPredictions.length}
            </p>
          </div>
        )}

        {/* Training Summary Section */}
        {/* Training Summary Section */}
        {showTrainingSummary && trainingSummary && (
          <div id="training-summary-section" className="mt-6 bg-gray-800 p-6 rounded-lg shadow-lg border border-gray-700 w-full">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-2xl font-bold text-blue-400">Training Summary</h2>
              <button
                onClick={() => setShowTrainingSummary(false)}
                className="text-sm text-gray-400 hover:text-white"
              >
                Hide Details
              </button>
            </div>

            <div className="space-y-3 text-sm">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                <div className="bg-gray-700 p-3 rounded">
                  <p className="text-xs text-gray-400">Best Val Loss (MSE)</p>
                  <p className="text-lg font-mono font-bold text-green-400">{trainingSummary.best_val_loss.toExponential(4)}</p>
                </div>
                <div className="bg-gray-700 p-3 rounded">
                  <p className="text-xs text-gray-400">Epochs Trained</p>
                  <p className="text-lg font-mono font-bold text-blue-400">{trainingSummary.epochs_trained}</p>
                </div>
                <div className="bg-gray-700 p-3 rounded">
                  <p className="text-xs text-gray-400">Training Time</p>
                  <p className="text-lg font-mono font-bold text-purple-400">{trainingSummary.training_time}s</p>
                </div>
                <div className="bg-gray-700 p-3 rounded">
                  <p className="text-xs text-gray-400">Test Split</p>
                  <p className="text-lg font-mono font-bold text-yellow-400">{(trainingSummary.test_split_size * 100).toFixed(0)}%</p>
                </div>
              </div>

              {/* Hyperparameters */}
              <details className="group" open>
                <summary className="cursor-pointer list-none flex justify-between items-center text-gray-300 font-bold hover:text-gray-200 bg-gray-700 p-3 rounded">
                  <span>Hyperparameters</span>
                  <span className="text-xs group-open:rotate-180 transition-transform">▼</span>
                </summary>
                <div className="mt-2 space-y-1 text-xs bg-gray-700 p-3 rounded">
                  <div className="flex justify-between border-b border-gray-600 pb-1">
                    <span className="text-gray-400">Layers:</span>
                    <span className="text-white font-mono">[{trainingSummary.config.layers.join(", ")}]</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-600 pb-1">
                    <span className="text-gray-400">Learning Rate:</span>
                    <span className="text-white font-mono">{trainingSummary.config.lr_init}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-600 pb-1">
                    <span className="text-gray-400">Batch Size:</span>
                    <span className="text-white font-mono">{trainingSummary.config.batch_size}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-600 pb-1">
                    <span className="text-gray-400">Dropout Rate:</span>
                    <span className="text-white font-mono">{trainingSummary.config.dropout_rate}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-600 pb-1">
                    <span className="text-gray-400">L2 Factor:</span>
                    <span className="text-white font-mono">{trainingSummary.config.l2factor}</span>
                  </div>
                  {trainingSummary.config.max_epochs && (
                    <div className="flex justify-between border-b border-gray-600 pb-1">
                      <span className="text-gray-400">Max Epochs:</span>
                      <span className="text-white font-mono">{trainingSummary.config.max_epochs}</span>
                    </div>
                  )}
                  {trainingSummary.config.max_time && (
                    <div className="flex justify-between border-b border-gray-600 pb-1">
                      <span className="text-gray-400">Max Time:</span>
                      <span className="text-white font-mono">{trainingSummary.config.max_time}s</span>
                    </div>
                  )}
                </div>
              </details>

              {/* Plot Controls */}
              {plots && (
                <div className="mt-4">
                  <div className="flex gap-4 mb-4 justify-center">
                    <label className="flex items-center space-x-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showLossPlot}
                        onChange={(e) => setShowLossPlot(e.target.checked)}
                        className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
                      />
                      <span className="text-sm font-medium text-gray-300">Show Loss</span>
                    </label>
                    <label className="flex items-center space-x-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showLRPlot}
                        onChange={(e) => setShowLRPlot(e.target.checked)}
                        className="w-4 h-4 text-blue-600 bg-gray-700 border-gray-600 rounded focus:ring-blue-500"
                      />
                      <span className="text-sm font-medium text-gray-300">Show Learning Rate</span>
                    </label>
                  </div>

                  <div className="bg-white p-2 rounded-lg">
                    {showLossPlot && showLRPlot ? (
                      <img src={`data:image/png;base64,${plots.loss_lr}`} alt="Loss and LR Plot" className="w-full h-auto" />
                    ) : showLossPlot ? (
                      <img src={`data:image/png;base64,${plots.loss}`} alt="Loss Plot" className="w-full h-auto" />
                    ) : showLRPlot ? (
                      <img src={`data:image/png;base64,${plots.lr}`} alt="LR Plot" className="w-full h-auto" />
                    ) : (
                      <div className="text-center text-gray-500 py-10">Select a metric to view plot</div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}