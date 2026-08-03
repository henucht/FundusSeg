using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Win32;
using MyApp.ViewModels;

namespace MyApp;

public partial class MainWindow : Window
{
    private MainViewModel _vm = null!;

    public MainWindow()
    {
        InitializeComponent();
        Loaded += (_, _) =>
        {
            _vm = (MainViewModel)App.Services.GetRequiredService(typeof(MainViewModel));
            DataContext = _vm;
        };
    }

    // ===== 窗口控制 =====
    private void TitleBarDrag(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton == MouseButton.Left) DragMove();
    }

    private void MinimizeClick(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void MaximizeClick(object sender, RoutedEventArgs e)
    {
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
        MaxBtn.Content = WindowState == WindowState.Maximized ? "❐" : "□";
    }

    private void CloseClick(object sender, RoutedEventArgs e) => Close();

    // ===== 文件菜单 =====
    private void OpenFileClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.ppm|所有文件|*.*"
        };
        if (dlg.ShowDialog() != true) return;
        var path = dlg.FileName;
        int tab = SidebarTabs.SelectedIndex;
        if (tab == 0) _vm.LesionInputPath = path;
        else if (tab == 1) _vm.GradeInputPath = path;
        else if (tab == 2) _vm.ScreenInputPath = path;
        else if (tab == 3) _vm.DiscCupInputPath = path;
        else if (tab == 4) _vm.VesselInputPath = path;
        else if (tab == 5) _vm.AvInputPath = path;
        else if (tab == 6) _vm.QuantInputPath = path;
    }

    // ===== 查看菜单：切换 Tab =====
    private void ViewLesionClick(object sender, RoutedEventArgs e) => SidebarTabs.SelectedIndex = 0;
    private void ViewDRClick(object sender, RoutedEventArgs e) => SidebarTabs.SelectedIndex = 1;
    private void ViewDiscCupClick(object sender, RoutedEventArgs e) => SidebarTabs.SelectedIndex = 2;
    private void ViewVesselClick(object sender, RoutedEventArgs e) => SidebarTabs.SelectedIndex = 3;

    // ===== 帮助 =====
    private void HelpMenu_Click(object sender, RoutedEventArgs e)
    {
        MessageBox.Show(
            "FundusSeg 帮助\n\n" +
            "【病灶分类】选择眼底图像，分析微动脉瘤、出血、渗出、棉絮斑等病变。\n" +
            "【DR 分级】选择眼底图像，评估糖尿病视网膜病变严重程度（0-4级）。\n" +
            "【视盘/视杯】分割视盘或视杯，计算杯盘比 CDR。\n" +
            "【血管分割】分割眼底血管网络。\n" +
            "【动静脉 A/V】分割动脉、静脉与血管。\n" +
            "【血管量化】计算 AVR、血管密度、弯曲度、分形维数、分支数。\n" +
            "【批量报告】对文件夹内所有眼底图生成 CSV/JSON/HTML 结构化报告。\n\n" +
            "快捷键：\n" +
            "  Ctrl+O  打开眼底图\n" +
            "  F1      帮助\n" +
            "  Alt+F4  退出",
            "帮助 — FundusSeg", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void AboutMenu_Click(object sender, RoutedEventArgs e)
    {
        MessageBox.Show(
            "FundusSeg v2.0\n\n" +
            "眼底影像分析工具\n\n" +
            "主要功能：\n" +
            "  \u00B7 病灶分类 \u2014 启发式图像处理\n" +
            "  \u00B7 DR 分级 \u2014 深度学习 CNN 5 级\n" +
            "  \u00B7 视盘/视杯分割 \u2014 杯盘比 CDR 计算\n" +
            "  \u00B7 血管分割 \u2014 血管网络提取\n" +
            "  \u00B7 动静脉 A/V \u2014 动脉/静脉分类\n" +
            "  \u00B7 血管量化 \u2014 AVR/密度/弯曲度/分形维数\n" +
            "  \u00B7 批量报告 \u2014 CSV/JSON/HTML\n\n" +
            "运行环境：Windows 10+, .NET 8.0\n" +
            "所有推理均在本地完成，零网络依赖。\n\n" +
            "\u00A9 2026 FundusSeg",
            "关于 \u2014 FundusSeg", MessageBoxButton.OK, MessageBoxImage.Information);
    }
}
