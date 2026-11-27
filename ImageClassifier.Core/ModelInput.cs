namespace ImageClassifier.Core;

public class ModelInput
{
    public byte[] Image { get; set; } = Array.Empty<byte>();
    public uint LabelAsKey { get; set; }
    public string ImagePath { get; set; } = string.Empty;
    public string Label { get; set; } = string.Empty;
}
