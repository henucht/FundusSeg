using CommunityToolkit.Mvvm.ComponentModel;

namespace MyApp.Models;

// 单个等级的概率条，用于在界面上绑定 ItemsControl。
public partial class GradeBarItem : ObservableObject
{
    [ObservableProperty]
    private string _label = "";

    [ObservableProperty]
    private double _probability;
}
