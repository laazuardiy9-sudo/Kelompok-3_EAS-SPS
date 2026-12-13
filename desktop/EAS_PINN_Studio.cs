using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace EasPinnStudio
{
    public class StudioControlForm : Form
    {
        private readonly string rootDir;
        private readonly int port;
        private readonly bool autoOpenApp;
        private readonly bool autoSyncOnBoot;
        private Process backendProc = null;
        private bool ownsBackend = false;

        private Label lblStatusBadge;
        private Label lblTelemetry;
        private TextBox txtLog;
        private System.Windows.Forms.Timer pollTimer;

        public StudioControlForm(string baseDir, int serverPort, bool openAppOnReady, bool doAutoSync)
        {
            this.rootDir = baseDir;
            this.port = serverPort;
            this.autoOpenApp = openAppOnReady;
            this.autoSyncOnBoot = doAutoSync;

            this.Text = "EAS SPS PINN Command Studio — Desktop App (GitHub Sync)";
            this.Size = new Size(880, 560);
            this.MinimumSize = new Size(760, 480);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(7, 13, 25);
            this.ForeColor = Color.FromArgb(226, 232, 240);
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            try
            {
                string icoPath = Path.Combine(this.rootDir, @"desktop\app.ico");
                if (File.Exists(icoPath)) this.Icon = new Icon(icoPath);
            }
            catch { }

            BuildUi();

            this.Shown += (s, e) =>
            {
                AppendLog("[BOOT] Menginisialisasi EAS SPS PINN Command Studio Desktop App...");
                AppendLog("[ROOT] Direktori Kerja: " + this.rootDir);
                ThreadPool.QueueUserWorkItem(_ => BootWorkflow());
                pollTimer.Start();
            };

            this.FormClosing += (s, e) =>
            {
                pollTimer.Stop();
                StopOwnedBackend();
            };
        }

        private void BuildUi()
        {
            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 76,
                BackColor = Color.FromArgb(15, 24, 43),
                Padding = new Padding(18, 12, 18, 12)
            };

            Label lblTitle = new Label
            {
                Text = "EAS SPS PINN COMMAND STUDIO",
                Font = new Font("Segoe UI", 14f, FontStyle.Bold),
                ForeColor = Color.FromArgb(248, 250, 252),
                AutoSize = true,
                Location = new Point(18, 11)
            };

            Label lblSub = new Label
            {
                Text = "App Mode + Auto-Sync GitHub  |  UCI 308, UCI 270, UCI 322  |  Pure-NumPy DSP + ODE + PINN Autograd",
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                ForeColor = Color.FromArgb(148, 163, 184),
                AutoSize = true,
                Location = new Point(18, 41)
            };

            lblStatusBadge = new Label
            {
                Text = "STARTING...",
                Font = new Font("Consolas", 10f, FontStyle.Bold),
                ForeColor = Color.FromArgb(245, 158, 11),
                BackColor = Color.FromArgb(21, 34, 59),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(176, 34),
                Location = new Point(664, 20),
                Anchor = AnchorStyles.Top | AnchorStyles.Right
            };

            header.Controls.Add(lblTitle);
            header.Controls.Add(lblSub);
            header.Controls.Add(lblStatusBadge);

            Panel amberLine = new Panel
            {
                Dock = DockStyle.Top,
                Height = 2,
                BackColor = Color.FromArgb(245, 158, 11)
            };

            Panel telePanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 38,
                BackColor = Color.FromArgb(13, 22, 40),
                Padding = new Padding(18, 9, 18, 7)
            };

            lblTelemetry = new Label
            {
                Text = "Endpoint: http://127.0.0.1:" + port + "  |  Menunggu sinkronisasi GitHub & server Python...",
                Font = new Font("Consolas", 9.2f, FontStyle.Regular),
                ForeColor = Color.FromArgb(56, 189, 248),
                Dock = DockStyle.Fill
            };
            telePanel.Controls.Add(lblTelemetry);

            FlowLayoutPanel btnBar = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                Height = 52,
                BackColor = Color.FromArgb(10, 17, 32),
                Padding = new Padding(14, 9, 14, 7),
                WrapContents = false
            };

            Button btnApp = MakeButton("▶ Buka App Studio", Color.FromArgb(16, 185, 129), Color.FromArgb(5, 20, 13));
            btnApp.Click += (s, e) => OpenNativeAppWindow();

            Button btnSync = MakeButton("🔄 Sync GitHub", Color.FromArgb(56, 189, 248), Color.FromArgb(6, 16, 31));
            btnSync.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => ManualSyncClick());

            Button btnVerify = MakeButton("⚡ Uji 38 DSP + EAS", Color.FromArgb(28, 45, 77), Color.White);
            btnVerify.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => RunVerifySuite());

            Button btnPdf = MakeButton("📄 Laporan PDF", Color.FromArgb(245, 158, 11), Color.FromArgb(15, 23, 42));
            btnPdf.Click += (s, e) => OpenReportPdf();

            Button btnShortcut = MakeButton("📌 Shortcut Desktop", Color.FromArgb(28, 45, 77), Color.White);
            btnShortcut.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => CreateDesktopShortcut());

            Button btnRestart = MakeButton("🔁 Restart Server", Color.FromArgb(28, 45, 77), Color.White);
            btnRestart.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ =>
            {
                StopOwnedBackend();
                EnsureBackendStarted(false);
            });

            btnBar.Controls.AddRange(new Control[] { btnApp, btnSync, btnVerify, btnPdf, btnShortcut, btnRestart });

            Panel logWrap = new Panel
            {
                Dock = DockStyle.Fill,
                Padding = new Padding(16, 10, 16, 16),
                BackColor = Color.FromArgb(7, 13, 25)
            };

            txtLog = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(9, 17, 33),
                ForeColor = Color.FromArgb(167, 243, 208),
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 9.3f)
            };
            logWrap.Controls.Add(txtLog);

            this.Controls.Add(logWrap);
            this.Controls.Add(btnBar);
            this.Controls.Add(telePanel);
            this.Controls.Add(amberLine);
            this.Controls.Add(header);

            pollTimer = new System.Windows.Forms.Timer { Interval = 2200 };
            pollTimer.Tick += (s, e) => PollServerHealth();
        }

        private Button MakeButton(string text, Color bg, Color fg)
        {
            Button b = new Button
            {
                Text = text,
                AutoSize = true,
                Height = 32,
                FlatStyle = FlatStyle.Flat,
                BackColor = bg,
                ForeColor = fg,
                Font = new Font("Segoe UI", 8.9f, FontStyle.Bold),
                Padding = new Padding(8, 2, 8, 2),
                Margin = new Padding(3, 0, 5, 0),
                Cursor = Cursors.Hand
            };
            b.FlatAppearance.BorderSize = 0;
            return b;
        }

        private void AppendLog(string msg)
        {
            if (this.IsDisposed) return;
            if (this.InvokeRequired)
            {
                try { this.BeginInvoke(new Action<string>(AppendLog), msg); } catch { }
                return;
            }
            string line = "[" + DateTime.Now.ToString("HH:mm:ss") + "] " + msg + Environment.NewLine;
            txtLog.AppendText(line);
        }

        private void BootWorkflow()
        {
            CleanOldSelfBinary();
            if (this.autoSyncOnBoot)
            {
                SyncWithGitHub(false);
            }
            EnsureBackendStarted(this.autoOpenApp);
        }

        private void ManualSyncClick()
        {
            bool updated = SyncWithGitHub(true);
            if (updated)
            {
                AppendLog("[SYNC] Memuat ulang server backend agar revisi GitHub langsung aktif...");
                StopOwnedBackend();
                EnsureBackendStarted(true);
            }
        }

        private void CleanOldSelfBinary()
        {
            try
            {
                string selfExe = Application.ExecutablePath;
                string oldExe = selfExe + ".old";
                if (File.Exists(oldExe)) File.Delete(oldExe);
            }
            catch { }
        }

        private static bool RunGit(string workDir, string args, int timeoutMs, out string stdout, out string stderr)
        {
            stdout = "";
            stderr = "";
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "git",
                    Arguments = args,
                    WorkingDirectory = workDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (Process p = Process.Start(psi))
                {
                    if (!p.WaitForExit(timeoutMs))
                    {
                        try { p.Kill(); } catch { }
                        stderr = "Timeout menghubungi GitHub.";
                        return false;
                    }
                    stdout = p.StandardOutput.ReadToEnd().Trim();
                    stderr = p.StandardError.ReadToEnd().Trim();
                    return p.ExitCode == 0;
                }
            }
            catch (Exception ex)
            {
                stderr = ex.Message;
                return false;
            }
        }

        private bool SyncWithGitHub(bool allowSelfRestart)
        {
            string so, se;
            if (!RunGit(this.rootDir, "rev-parse --short HEAD", 4000, out so, out se))
            {
                AppendLog("[SYNC] Git tidak tersedia atau bukan repositori Git; lanjutkan mode lokal.");
                return false;
            }
            string oldHead = so;

            string dirty;
            if (RunGit(this.rootDir, "status --porcelain", 4000, out dirty, out se) && !string.IsNullOrEmpty(dirty))
            {
                AppendLog("[SYNC] Ada perubahan lokal belum di-commit; melewati git pull otomatis (HEAD = " + oldHead + ").");
                return false;
            }

            AppendLog("[SYNC] Memeriksa pembaruan revisi dari origin/main (GitHub)...");
            if (!RunGit(this.rootDir, "fetch origin main --quiet", 8000, out so, out se))
            {
                AppendLog("[SYNC] Tidak dapat menjangkau GitHub (offline/timeout); memakai versi lokal " + oldHead + ".");
                return false;
            }

            string behindStr;
            if (!RunGit(this.rootDir, "rev-list --count HEAD..origin/main", 4000, out behindStr, out se) || behindStr == "0")
            {
                AppendLog("[SYNC] Sudah sinkron dengan GitHub (HEAD = " + oldHead + ").");
                return false;
            }

            string changedFiles;
            RunGit(this.rootDir, "diff --name-only HEAD..origin/main", 4000, out changedFiles, out se);
            bool exeUpdated = changedFiles.IndexOf("EAS_PINN_Studio.exe", StringComparison.OrdinalIgnoreCase) >= 0;

            if (exeUpdated && allowSelfRestart)
            {
                try
                {
                    string selfExe = Application.ExecutablePath;
                    File.Move(selfExe, selfExe + ".old");
                    if (RunGit(this.rootDir, "pull --ff-only origin main", 15000, out so, out se))
                    {
                        AppendLog("[SYNC] Biner App diperbarui dari GitHub; memulai ulang aplikasi...");
                        Process.Start(selfExe);
                        this.BeginInvoke(new Action(() => this.Close()));
                        return true;
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[SYNC] Gagal memperbarui EXE yang sedang aktif: " + ex.Message);
                    return false;
                }
            }

            if (RunGit(this.rootDir, "pull --ff-only origin main", 15000, out so, out se))
            {
                string newHead;
                RunGit(this.rootDir, "rev-parse --short HEAD", 4000, out newHead, out se);
                AppendLog("[SYNC] Berhasil menarik " + behindStr + " commit baru (" + oldHead + " -> " + newHead + ")!");
                return true;
            }
            AppendLog("[SYNC] Gagal pull otomatis: " + se);
            return false;
        }

        public static string FindPythonExe(string workDir)
        {
            string[] venvs = new string[]
            {
                Path.Combine(workDir, @".venv\Scripts\python.exe"),
                Path.Combine(workDir, @"venv\Scripts\python.exe")
            };
            foreach (string v in venvs)
            {
                if (File.Exists(v)) return v;
            }

            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in pathEnv.Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
            {
                try
                {
                    string cleanDir = dir.Trim().Trim('"');
                    if (string.IsNullOrEmpty(cleanDir) || cleanDir.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) >= 0) continue;
                    string cand = Path.Combine(cleanDir, "python.exe");
                    if (File.Exists(cand)) return cand;
                }
                catch { }
            }

            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string[] std = new string[]
            {
                Path.Combine(localApp, @"Programs\Python\Python311\python.exe"),
                Path.Combine(localApp, @"Programs\Python\Python312\python.exe"),
                Path.Combine(localApp, @"Programs\Python\Python313\python.exe")
            };
            foreach (string s in std)
            {
                if (File.Exists(s)) return s;
            }
            return "python";
        }

        public static bool CheckHealthSync(int p, out string rawJson)
        {
            rawJson = "";
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + p + "/api/health");
                req.Timeout = 1500;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    rawJson = sr.ReadToEnd();
                    return resp.StatusCode == HttpStatusCode.OK;
                }
            }
            catch
            {
                return false;
            }
        }

        private void EnsureBackendStarted(bool launchWindowWhenReady)
        {
            string health;
            if (CheckHealthSync(this.port, out health))
            {
                AppendLog("[OK] Server dashboard sudah aktif di http://127.0.0.1:" + this.port);
                if (launchWindowWhenReady) OpenNativeAppWindow();
                return;
            }

            string py = FindPythonExe(this.rootDir);
            string srvScript = Path.Combine(this.rootDir, @"dashboard\server.py");
            if (!File.Exists(srvScript))
            {
                AppendLog("[ERR] Tidak menemukan dashboard\\server.py di: " + srvScript);
                return;
            }

            AppendLog("[SPAWN] Menjalankan Python Engine: " + py);
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = py,
                Arguments = "\"" + srvScript + "\" --no-browser --port " + this.port,
                WorkingDirectory = this.rootDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };

            try
            {
                backendProc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                backendProc.OutputDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("[SRV] " + e.Data); };
                backendProc.ErrorDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("[LOG] " + e.Data); };
                backendProc.Start();
                backendProc.BeginOutputReadLine();
                backendProc.BeginErrorReadLine();
                ownsBackend = true;
                AppendLog("[PID] Backend Python aktif dengan PID=" + backendProc.Id);

                for (int attempt = 0; attempt < 30; attempt++)
                {
                    Thread.Sleep(250);
                    if (CheckHealthSync(this.port, out health))
                    {
                        AppendLog("[READY] Command Studio siap di http://127.0.0.1:" + this.port);
                        if (launchWindowWhenReady) OpenNativeAppWindow();
                        return;
                    }
                }
                AppendLog("[WARN] Server membutuhkan waktu lebih lama; masih memantau...");
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal menjalankan backend: " + ex.Message);
            }
        }

        private void StopOwnedBackend()
        {
            try
            {
                if (ownsBackend && backendProc != null && !backendProc.HasExited)
                {
                    backendProc.Kill();
                    ownsBackend = false;
                    AppendLog("[STOP] Backend Python dihentikan bersih.");
                }
            }
            catch { }
        }

        private void PollServerHealth()
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                string json;
                bool ok = CheckHealthSync(this.port, out json);
                if (this.IsDisposed) return;
                try
                {
                    this.BeginInvoke(new Action(() =>
                    {
                        if (ok)
                        {
                            lblStatusBadge.Text = "ONLINE : " + this.port;
                            lblStatusBadge.ForeColor = Color.FromArgb(52, 211, 153);
                            lblTelemetry.Text = "LIVE http://127.0.0.1:" + this.port + "  |  " + json.Replace("{", "").Replace("}", "").Replace("\"", "");
                        }
                        else
                        {
                            lblStatusBadge.Text = "OFFLINE";
                            lblStatusBadge.ForeColor = Color.FromArgb(244, 63, 94);
                        }
                    }));
                }
                catch { }
            });
        }

        private void OpenNativeAppWindow()
        {
            string url = "http://127.0.0.1:" + this.port;
            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string[] appBrowsers = new string[]
            {
                @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Google\Chrome\Application\chrome.exe",
                @"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                Path.Combine(localApp, @"Google\Chrome\Application\chrome.exe")
            };
            foreach (string bp in appBrowsers)
            {
                if (File.Exists(bp))
                {
                    AppendLog("[APP] Membuka jendela Desktop App (" + Path.GetFileName(bp) + " --app): " + url);
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = bp,
                        Arguments = "--app=" + url + " --window-size=1460,920",
                        UseShellExecute = true
                    });
                    return;
                }
            }
            AppendLog("[WEB] Browser App mode tidak ditemukan; membuka browser default.");
            Process.Start(new ProcessStartInfo { FileName = url, UseShellExecute = true });
        }

        private void OpenReportPdf()
        {
            string pdf = Path.Combine(this.rootDir, @"report\main.pdf");
            if (File.Exists(pdf))
            {
                AppendLog("[PDF] Membuka laporan IEEE: " + pdf);
                Process.Start(new ProcessStartInfo { FileName = pdf, UseShellExecute = true });
            }
            else
            {
                AppendLog("[WARN] report\\main.pdf tidak ditemukan di " + pdf);
            }
        }

        private void RunVerifySuite()
        {
            string py = FindPythonExe(this.rootDir);
            string verifyScript = Path.Combine(this.rootDir, @"scripts\verify_all.py");
            AppendLog("[TEST] Menjalankan verifikasi penuh EAS (38 uji DSP + 9 JSON + 14 figur + PDF)...");
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = "\"" + verifyScript + "\"",
                    WorkingDirectory = this.rootDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (Process p = Process.Start(psi))
                {
                    string stdout = p.StandardOutput.ReadToEnd();
                    string stderr = p.StandardError.ReadToEnd();
                    p.WaitForExit();
                    foreach (string ln in stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                        AppendLog("  " + ln);
                    if (!string.IsNullOrEmpty(stderr)) AppendLog("[STDERR] " + stderr);
                }
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal menjalankan verify_all.py: " + ex.Message);
            }
        }

        private void CreateDesktopShortcut()
        {
            try
            {
                string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                string lnkPath = Path.Combine(desktopDir, "EAS SPS PINN Studio.lnk");
                string targetExe = Application.ExecutablePath;
                string icoPath = Path.Combine(this.rootDir, @"desktop\app.ico");
                string psCmd =
                    "$ws = New-Object -ComObject WScript.Shell; " +
                    "$s = $ws.CreateShortcut('" + lnkPath.Replace("'", "''") + "'); " +
                    "$s.TargetPath = '" + targetExe.Replace("'", "''") + "'; " +
                    "$s.WorkingDirectory = '" + this.rootDir.Replace("'", "''") + "'; " +
                    (File.Exists(icoPath) ? "$s.IconLocation = '" + icoPath.Replace("'", "''") + "'; " : "") +
                    "$s.Description = 'EAS SPS PINN Command Studio (GitHub Auto-Sync App)'; " +
                    "$s.Save()";

                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = "-NoProfile -ExecutionPolicy Bypass -Command \"" + psCmd.Replace("\"", "\\\"") + "\"",
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                using (Process p = Process.Start(psi))
                {
                    p.WaitForExit(8000);
                }
                AppendLog("[SHORTCUT] Tersimpan shortcut desktop: " + lnkPath);
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal membuat shortcut desktop: " + ex.Message);
            }
        }
    }

    static class Program
    {
        [STAThread]
        static int Main(string[] args)
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            if (!File.Exists(Path.Combine(exeDir, @"dashboard\server.py")))
            {
                DirectoryInfo parent = Directory.GetParent(exeDir);
                if (parent != null && File.Exists(Path.Combine(parent.FullName, @"dashboard\server.py")))
                {
                    exeDir = parent.FullName;
                }
            }

            int port = 8050;
            bool openApp = true;
            bool autoSync = true;
            bool verifyOnly = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--no-app-window" || args[i] == "--no-browser") openApp = false;
                if (args[i] == "--no-sync") autoSync = false;
                if (args[i] == "--verify") verifyOnly = true;
                if (args[i] == "--port" && i + 1 < args.Length) int.TryParse(args[i + 1], out port);
            }

            if (verifyOnly)
            {
                string json;
                if (StudioControlForm.CheckHealthSync(port, out json))
                {
                    Console.WriteLine("VERIFY_ALREADY_ONLINE:" + json);
                    return 0;
                }
                string py = StudioControlForm.FindPythonExe(exeDir);
                string srv = Path.Combine(exeDir, @"dashboard\server.py");
                Process p = Process.Start(new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = "\"" + srv + "\" --no-browser --port " + port,
                    WorkingDirectory = exeDir,
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
                try
                {
                    for (int k = 0; k < 30; k++)
                    {
                        Thread.Sleep(250);
                        if (StudioControlForm.CheckHealthSync(port, out json))
                        {
                            Console.WriteLine("VERIFY_ONLINE:" + json);
                            return 0;
                        }
                    }
                    return 2;
                }
                finally
                {
                    try { if (p != null && !p.HasExited) p.Kill(); } catch { }
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new StudioControlForm(exeDir, port, openApp, autoSync));
            return 0;
        }
    }
}
