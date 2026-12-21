# Windows PowerShell 7. Render a fresh terminal animation from the installed CLI.
using namespace System.Drawing
using namespace System.Windows.Media.Imaging
param([string]$Cli = 'kalibrag')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName PresentationCore
Push-Location "$PSScriptRoot\.."
try {
    $version = & $Cli --version
    if ($LASTEXITCODE) { throw 'Version check failed' }
    $helpLines = & $Cli --help
    if ($LASTEXITCODE) { throw 'CLI help failed' }
    $commands = (($helpLines -join "`n") -replace '\n {24}', ' ') -split "`n" |
        Where-Object { $_ -match '^    [a-z]+\s{2}' }
    $config = 'examples/rag_example/config.yaml'
    $scores = & $Cli run --config $config --isolated
    if ($LASTEXITCODE) { throw 'Recorded example failed' }

    $gif = [GifBitmapEncoder]::new()
    $delays = [Collections.Generic.List[uint16]]::new()
    $font = [Font]::new('Consolas', 16, [FontStyle]::Regular, [GraphicsUnit]::Pixel)
    $small = [Font]::new('Consolas', 13, [FontStyle]::Regular, [GraphicsUnit]::Pixel)
    $colors = @{}
    foreach ($hex in '0b0d10','14171c','282d34','ff605c','ffbd44','28c840','eef1f2','4fd1c5','e0a344','98a2ad','45ed94') {
        $colors[$hex] = [SolidBrush]::new([ColorTranslator]::FromHtml("#$hex"))
    }
    $rows = [Collections.Generic.List[object]]::new()
    function Add-TerminalFrame([int]$Delay) {
        $bmp = [Bitmap]::new(960,520)
        $g = [Graphics]::FromImage($bmp)
        $g.TextRenderingHint = [Text.TextRenderingHint]::AntiAliasGridFit
        $g.Clear($colors['0b0d10'].Color)
        $g.FillRectangle($colors['14171c'],0,0,960,38)
        $g.FillRectangle($colors['282d34'],0,38,960,1)
        $g.DrawRectangle([Pens]::DarkSlateGray,0,0,959,519)
        $x = 18
        foreach ($color in 'ff605c','ffbd44','28c840') {
            $g.FillEllipse($colors[$color],$x,13,11,11)
            $x += 18
        }
        $title = "$version  (zero-key example)"
        $g.DrawString($title,$small,$colors['98a2ad'],936-$g.MeasureString($title,$small).Width,10)
        $y = 55
        $style = [StringFormat]::GenericTypographic
        $style.FormatFlags = $style.FormatFlags -bor [StringFormatFlags]::MeasureTrailingSpaces
        foreach ($row in $rows) {
            $x = 27.0
            foreach ($part in $row) {
                $g.DrawString($part.text,$font,$colors[$part.color],[PointF]::new($x,$y),$style)
                $x += $g.MeasureString($part.text,$font,900,$style).Width
            }
            $y += 23
        }
        $g.FillRectangle($colors['45ed94'],[int]$x+2,$y-22,9,17)
        $stream = [IO.MemoryStream]::new()
        $bmp.Save($stream,[Imaging.ImageFormat]::Png)
        $stream.Position = 0
        $im = [BitmapFrame]::Create($stream,[BitmapCreateOptions]::None,[BitmapCacheOption]::OnLoad)
        $gif.Frames.Add($im)
        $delays.Add($Delay)
        $stream.Dispose()
        $g.Dispose()
        $bmp.Dispose()
    }
    function Add-CommandAnimation([string]$Command) {
        $rows.Add(@())
        for ($i = 0; $i -lt $Command.Length + 4; $i += 4) {
            $typed = $Command.Substring(0,[Math]::Min($i,$Command.Length))
            $rows[-1] = @(@{text='$ ';color='45ed94'},@{text=$typed;color='eef1f2'})
            Add-TerminalFrame 10
        }
    }
    Add-CommandAnimation 'kalibrag --version'
    $rows.Add(@{text=$version;color='4fd1c5'})
    Add-TerminalFrame 70
    $rows.Add(@())
    Add-CommandAnimation 'kalibrag --help'
    foreach ($line in $commands) {
        $fields = $line.Trim() -split '\s{2,}',2
        $rows.Add(@{text=('  {0,-10}{1}' -f $fields[0],$fields[1]);color='98a2ad'})
    }
    Add-TerminalFrame 170
    $rows.Add(@())
    Add-CommandAnimation "kalibrag run --config $config --isolated"
    foreach ($line in $scores) {
        if ($line -match '^  (\w+: )(.+)$') {
            $rows.Add(@(@{text="  $($Matches[1])";color='98a2ad'},@{text=$Matches[2];color='45ed94'}))
        } else {
            $color = if ($line.StartsWith('Report')) { '4fd1c5' } else { 'e0a344' }
            $rows.Add(@{text=$line;color=$color})
        }
        Add-TerminalFrame $(if ($line -eq $scores[-1]) { 400 } else { 23 })
    }
    $output = [IO.MemoryStream]::new()
    $gif.Save($output)
    # Insert the infinite-loop application extension after the global palette.
    $bytes = $output.ToArray()
    # WPF writes zero delays even when BitmapMetadata specifies them.
    $controls = [regex]::Matches([Text.Encoding]::Latin1.GetString($bytes), '\x21\xf9\x04....\x00\x2c', 'Singleline')
    if ($controls.Count -ne $delays.Count) { throw 'Unexpected GIF control blocks' }
    for ($index = 0; $index -lt $controls.Count; $index++) {
        [BitConverter]::GetBytes($delays[$index]).CopyTo($bytes, $controls[$index].Index + 4)
    }
    $offset = 13
    if ($bytes[10] -band 128) { $offset += 6 -shl ($bytes[10] -band 7) }
    $loop = [byte[]](33,255,11) + [Text.Encoding]::ASCII.GetBytes('NETSCAPE2.0') + [byte[]](3,1,0,0,0)
    [IO.File]::WriteAllBytes("$PSScriptRoot\..\docs\assets\kalibrag-demo.gif",
        $bytes[0..($offset-1)] + $loop + $bytes[$offset..($bytes.Length-1)])
    $output.Dispose()
    $font.Dispose()
    $small.Dispose()
    foreach ($brush in $colors.Values) { $brush.Dispose() }
} finally {
    Pop-Location
}
