using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;
using ImageClassifier.Core;
using Microsoft.Win32;

namespace ImageClassifier.Wpf;

public partial class MainWindow : Window
{
    private readonly ImagePredictionService? _predictionService;

    public MainWindow()
    {
        InitializeComponent();
        var modelPath = Path.Combine(AppContext.BaseDirectory, "imageClassifier.zip");
        if (File.Exists(modelPath))
            _predictionService = new ImagePredictionService(modelPath);
        else
            ResultText.Text = "Файл модели imageClassifier.zip не найден.";
    }

    private async void OnSelectImage_Click(object sender, RoutedEventArgs e)
    {
        if (_predictionService == null)
        {
            ResultText.Text = "Сначала обучите модель и добавьте imageClassifier.zip в проект.";
            return;
        }

        var dialog = new OpenFileDialog
        {
            Filter = "Изображения (*.jpg;*.jpeg;*.png)|*.jpg;*.jpeg;*.png|Все файлы (*.*)|*.*"
        };

        if (dialog.ShowDialog() != true)
            return;

        PreviewImage.Source = new BitmapImage(new Uri(dialog.FileName));
        ResultText.Text = "Анализ...";

        try
        {
            var result = await Task.Run(() => _predictionService.Predict(dialog.FileName));
            ResultText.Text = $"Модель думает, что это: {result.PredictedLabel}";
        }
        catch (Exception ex)
        {
            ResultText.Text = $"Ошибка: {ex.Message}";
        }
    }
}
