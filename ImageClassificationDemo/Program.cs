using Microsoft.ML;
using Microsoft.ML.Vision;
using ImageClassifier.Core;

var mlContext = new MLContext();

var trainFolder = Path.Combine(Environment.CurrentDirectory, "assets", "train");
var allData = LoadImagesFromDirectory(trainFolder).ToList();

if (allData.Count == 0)
{
    Console.WriteLine($"Изображения не найдены в папке: {trainFolder}");
    return;
}

var dataView = mlContext.Data.LoadFromEnumerable(allData);
var shuffledData = mlContext.Data.ShuffleRows(dataView);

var preprocessingPipeline = mlContext.Transforms.Conversion
    .MapValueToKey(outputColumnName: "LabelAsKey", inputColumnName: "Label")
    .Append(mlContext.Transforms.LoadRawImageBytes(
        outputColumnName: "Image",
        imageFolder: null,
        inputColumnName: "ImagePath"));

var preProcessedData = preprocessingPipeline.Fit(shuffledData).Transform(shuffledData);

var split = mlContext.Data.TrainTestSplit(preProcessedData, testFraction: 0.2);
var trainData = split.TrainSet;
var testData = split.TestSet;

var classifierOptions = new ImageClassificationTrainer.Options
{
    FeatureColumnName = "Image",
    LabelColumnName = "LabelAsKey",
    Arch = ImageClassificationTrainer.Architecture.InceptionV3
};

var trainingPipeline = mlContext.MulticlassClassification.Trainers
    .ImageClassification(classifierOptions)
    .Append(mlContext.Transforms.Conversion
        .MapKeyToValue(outputColumnName: "PredictedLabel", inputColumnName: "PredictedLabel"));

Console.WriteLine("Обучение модели...");
var trainedModel = trainingPipeline.Fit(trainData);

var modelPath = "imageClassifier.zip";
mlContext.Model.Save(trainedModel, trainData.Schema, modelPath);

var predictions = trainedModel.Transform(testData);
var metrics = mlContext.MulticlassClassification.Evaluate(
    predictions,
    labelColumnName: "LabelAsKey",
    predictedLabelColumnName: "PredictedLabel");

Console.WriteLine($"Точность (MicroAccuracy): {metrics.MicroAccuracy:P2}");
Console.WriteLine($"Точность (MacroAccuracy): {metrics.MacroAccuracy:P2}");
Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

var testImagePath = Path.Combine(Environment.CurrentDirectory, "assets", "test", "food", "pizza.jpg");
if (!File.Exists(testImagePath))
{
    var testFolder = Path.Combine(Environment.CurrentDirectory, "assets", "test");
    testImagePath = LoadImagesFromDirectory(testFolder).FirstOrDefault()?.ImagePath ?? string.Empty;
}

if (!string.IsNullOrEmpty(testImagePath))
{
    var service = new ImagePredictionService(modelPath);
    var prediction = service.Predict(testImagePath);
    Console.WriteLine($"Файл: {prediction.ImagePath}");
    Console.WriteLine($"Модель думает, что это: {prediction.PredictedLabel}");
}

static IEnumerable<ImageData> LoadImagesFromDirectory(string folder)
{
    if (!Directory.Exists(folder))
        yield break;

    var files = Directory.GetFiles(folder, "*", SearchOption.AllDirectories);
    foreach (var file in files)
    {
        var ext = Path.GetExtension(file).ToLowerInvariant();
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png")
            continue;

        var label = Directory.GetParent(file)?.Name ?? Path.GetFileName(file);
        yield return new ImageData
        {
            ImagePath = file,
            Label = label
        };
    }
}
