using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace EasPinnStudio
{
    public class StudioControlForm : Form
    {
        private readonly string rootDir;
        private int port;
        private readonly bool autoOpenApp;
        private readonly bool autoSyncOnBoot;
        private readonly object backendLock = new object();
        private Process backendProc = null;
        private bool ownsBackend = false;
        private int pollInFlight = 0;
        private int verifyInFlight = 0;
        private int syncInFlight = 0;
        private int restartInFlight = 0;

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

            this.Text = "EAS SPS PINN Command Studio — Offline Desktop App";
            this.AutoScaleMode = AutoScaleMode.Dpi;
            this.Size = new Size(980, 600);
            this.MinimumSize = new Size(800, 500);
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
                Text = "Offline Ready (App Mode)  |  UCI 308, UCI 270, UCI 322  |  Pure-NumPy DSP + ODE + PINN Autograd",
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                ForeColor = Color.FromArgb(148, 163, 184),
                AutoSize = true,
                MaximumSize = new Size(560, 0),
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
                Location = new Point(764, 20),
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
                Text = "Endpoint: http://127.0.0.1:" + port + "  |  Mode Offline-Ready — menyalakan server lokal Python...",
                Font = new Font("Consolas", 9.2f, FontStyle.Regular),
                ForeColor = Color.FromArgb(56, 189, 248),
                Dock = DockStyle.Fill
            };
            telePanel.Controls.Add(lblTelemetry);

            FlowLayoutPanel btnBar = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                BackColor = Color.FromArgb(10, 17, 32),
                Padding = new Padding(14, 8, 14, 6),
                WrapContents = true
            };

            Button btnApp = MakeButton("▶ Buka App Studio", Color.FromArgb(16, 185, 129), Color.FromArgb(5, 20, 13));
            btnApp.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => EnsureBackendStarted(true));

            Button btnSync = MakeButton("🔄 Sync GitHub", Color.FromArgb(56, 189, 248), Color.FromArgb(6, 16, 31));
            btnSync.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => ManualSyncClick());

            Button btnVerify = MakeButton("⚡ Uji 38 DSP + EAS", Color.FromArgb(28, 45, 77), Color.White);
            btnVerify.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => RunVerifySuite());

            Button btnPdf = MakeButton("📄 PDF IEEE", Color.FromArgb(245, 158, 11), Color.FromArgb(15, 23, 42));
            btnPdf.Click += (s, e) => OpenReportPdf(@"report\main.pdf", "Laporan IEEE");

            Button btnBabPdf = MakeButton("📘 PDF BAB", Color.FromArgb(30, 58, 95), Color.White);
            btnBabPdf.Click += (s, e) => OpenReportPdf(@"report\laporan_sps_bab.pdf", "Laporan BAB/ITS");

            Button btnShortcut = MakeButton("📌 Shortcut Desktop", Color.FromArgb(28, 45, 77), Color.White);
            btnShortcut.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => CreateDesktopShortcut());

            Button btnRestart = MakeButton("🔁 Restart Server", Color.FromArgb(28, 45, 77), Color.White);
            btnRestart.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => RestartBackendSafely());

            btnBar.Controls.AddRange(new Control[] { btnApp, btnSync, btnVerify, btnPdf, btnBabPdf, btnShortcut, btnRestart });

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
                Margin = new Padding(3, 2, 5, 2),
                Cursor = Cursors.Hand
            };
            b.FlatAppearance.BorderSize = 0;
            return b;
        }

        private void AppendLog(string msg)
        {
            if (this.IsDisposed || txtLog == null || txtLog.IsDisposed) return;
            if (this.InvokeRequired)
            {
                try { this.BeginInvoke(new Action<string>(AppendLog), msg); } catch { }
                return;
            }
            if (this.IsDisposed || txtLog.IsDisposed) return;
            if (txtLog.TextLength > 60000) txtLog.Clear();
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
            else
            {
                AppendLog("[MODE] Mode Offline-Ready aktif (langsung menyalakan server lokal tanpa menunggu GitHub).");
            }
            AppendLog("[INFO] Biarkan jendela Studio ini terbuka saat memakai App; menutup jendela ini otomatis menghentikan server Python.");
            EnsureBackendStarted(this.autoOpenApp);
        }

        private void ManualSyncClick()
        {
            if (Interlocked.CompareExchange(ref syncInFlight, 1, 0) != 0)
            {
                AppendLog("[SYNC] Sinkronisasi GitHub sedang berlangsung...");
                return;
            }
            try
            {
                bool updated = SyncWithGitHub(true);
                if (updated)
                {
                    AppendLog("[SYNC] Memuat ulang server backend agar revisi GitHub langsung aktif...");
                    RestartBackendSafely();
                }
            }
            finally
            {
                Interlocked.Exchange(ref syncInFlight, 0);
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
                    StringBuilder outSb = new StringBuilder();
                    StringBuilder errSb = new StringBuilder();
                    p.OutputDataReceived += (s, e) => { if (e.Data != null) outSb.AppendLine(e.Data); };
                    p.ErrorDataReceived += (s, e) => { if (e.Data != null) errSb.AppendLine(e.Data); };
                    p.BeginOutputReadLine();
                    p.BeginErrorReadLine();
                    if (!p.WaitForExit(timeoutMs))
                    {
                        try { p.Kill(); } catch { }
                        stderr = "Timeout menghubungi GitHub.";
                        return false;
                    }
                    p.WaitForExit();
                    stdout = outSb.ToString().Trim();
                    stderr = errSb.ToString().Trim();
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

            string branch = "main";
            if (RunGit(this.rootDir, "rev-parse --abbrev-ref HEAD", 4000, out branch, out se))
            {
                if (string.IsNullOrEmpty(branch) || branch == "HEAD") branch = "main";
            }
            else
            {
                branch = "main";
            }

            string dirty;
            if (RunGit(this.rootDir, "status --porcelain", 4000, out dirty, out se) && !string.IsNullOrEmpty(dirty))
            {
                AppendLog("[SYNC] Ada perubahan lokal belum di-commit; melewati git pull otomatis (" + branch + " @ " + oldHead + ").");
                return false;
            }

            AppendLog("[SYNC] Memeriksa pembaruan revisi dari origin/" + branch + " (GitHub)...");
            if (!RunGit(this.rootDir, "fetch origin " + branch + " --quiet", 8000, out so, out se))
            {
                AppendLog("[SYNC] Tidak dapat menjangkau GitHub (offline/timeout); memakai versi lokal " + oldHead + ".");
                return false;
            }

            string behindStr;
            if (!RunGit(this.rootDir, "rev-list --count HEAD..origin/" + branch, 4000, out behindStr, out se) || behindStr == "0")
            {
                AppendLog("[SYNC] Sudah sinkron dengan GitHub (" + branch + " @ " + oldHead + ").");
                return false;
            }

            string changedFiles;
            RunGit(this.rootDir, "diff --name-only HEAD..origin/" + branch, 4000, out changedFiles, out se);
            bool exeUpdated = changedFiles.IndexOf("EAS_PINN_Studio.exe", StringComparison.OrdinalIgnoreCase) >= 0;

            if (exeUpdated && allowSelfRestart)
            {
                string selfExe = Application.ExecutablePath;
                string oldExe = selfExe + ".old";
                bool moved = false;
                try
                {
                    if (File.Exists(oldExe)) File.Delete(oldExe);
                    File.Move(selfExe, oldExe);
                    moved = true;
                    if (RunGit(this.rootDir, "pull --ff-only origin " + branch, 15000, out so, out se) && File.Exists(selfExe))
                    {
                        AppendLog("[SYNC] Biner App diperbarui dari GitHub; memulai ulang aplikasi...");
                        Process.Start(selfExe);
                        this.BeginInvoke(new Action(() => this.Close()));
                        return true;
                    }
                    if (!File.Exists(selfExe) && File.Exists(oldExe)) File.Move(oldExe, selfExe);
                    AppendLog("[SYNC] Pull biner batal; memulihkan versi EXE lokal (" + se + ").");
                    return false;
                }
                catch (Exception ex)
                {
                    try { if (moved && !File.Exists(selfExe) && File.Exists(oldExe)) File.Move(oldExe, selfExe); } catch { }
                    AppendLog("[SYNC] Gagal memperbarui EXE yang sedang aktif: " + ex.Message);
                    return false;
                }
            }

            if (RunGit(this.rootDir, "pull --ff-only origin " + branch, 15000, out so, out se))
            {
                string newHead;
                RunGit(this.rootDir, "rev-parse --short HEAD", 4000, out newHead, out se);
                AppendLog("[SYNC] Berhasil menarik " + behindStr + " commit baru pada " + branch + " (" + oldHead + " -> " + newHead + ")!");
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
                Path.Combine(localApp, @"Programs\Python\Python313\python.exe"),
                Path.Combine(localApp, @"Programs\Python\Python310\python.exe"),
                Path.Combine(localApp, @"Programs\Python\Python314\python.exe")
            };
            foreach (string s in std)
            {
                if (File.Exists(s)) return s;
            }
            return "python";
        }

        private static bool IsPortListening(int p)
        {
            try
            {
                using (TcpClient probe = new TcpClient())
                {
                    IAsyncResult ar = probe.BeginConnect("127.0.0.1", p, null, null);
                    if (!ar.AsyncWaitHandle.WaitOne(120, false)) return false;
                    probe.EndConnect(ar);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        public static bool CheckHealthSync(int p, out string rawJson)
        {
            rawJson = "";
            try
            {
                if (!IsPortListening(p)) return false;
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + p + "/api/health");
                req.Proxy = null;
                req.Timeout = 3000;
                req.ReadWriteTimeout = 3000;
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

        private void RestartBackendSafely()
        {
            if (Interlocked.CompareExchange(ref restartInFlight, 1, 0) != 0)
            {
                AppendLog("[INFO] Restart server sedang berlangsung; harap tunggu...");
                return;
            }
            try
            {
                StopOwnedBackend();
                Thread.Sleep(250);
                string h;
                if (CheckHealthSync(this.port, out h))
                {
                    AppendLog("[WARN] Port " + this.port + " masih dipakai proses lain di luar aplikasi ini (eksternal).");
                }
                EnsureBackendStarted(false);
            }
            finally
            {
                Interlocked.Exchange(ref restartInFlight, 0);
            }
        }

        private void EnsureBackendStarted(bool launchWindowWhenReady)
        {
            lock (backendLock)
            {
                string health;
                if (CheckHealthSync(this.port, out health) && health.IndexOf("\"3.1-offline\"", StringComparison.Ordinal) >= 0)
                {
                    AppendLog("[OK] Server dashboard aktif di http://127.0.0.1:" + this.port);
                    if (launchWindowWhenReady) OpenNativeAppWindow();
                    return;
                }

                // Jika port dipakai aplikasi lain atau server versi lama, pindah otomatis ke port bebas
                int chosenPort = this.port;
                while (IsPortListening(chosenPort) && !(CheckHealthSync(chosenPort, out health) && health.IndexOf("\"3.1-offline\"", StringComparison.Ordinal) >= 0) && chosenPort < this.port + 10)
                {
                    chosenPort++;
                }
                if (chosenPort != this.port)
                {
                    AppendLog("[PORT] Port " + this.port + " sibuk / versi lama; beralih otomatis ke port " + chosenPort + ".");
                    this.port = chosenPort;
                    if (CheckHealthSync(this.port, out health) && health.IndexOf("\"3.1-offline\"", StringComparison.Ordinal) >= 0)
                    {
                        AppendLog("[OK] Server dashboard aktif di http://127.0.0.1:" + this.port);
                        if (launchWindowWhenReady) OpenNativeAppWindow();
                        return;
                    }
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
                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";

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

                    for (int attempt = 0; attempt < 60; attempt++)
                    {
                        Thread.Sleep(250);
                        if (backendProc.HasExited)
                        {
                            AppendLog("[ERR] Proses backend berhenti tiba-tiba dengan kode " + backendProc.ExitCode);
                            ownsBackend = false;
                            return;
                        }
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
        }

        public static void KillProcessTree(Process proc)
        {
            if (proc == null) return;
            try
            {
                if (!proc.HasExited)
                {
                    using (Process tk = Process.Start(new ProcessStartInfo
                    {
                        FileName = "taskkill",
                        Arguments = "/F /T /PID " + proc.Id,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    }))
                    {
                        if (tk != null) tk.WaitForExit(3000);
                    }
                }
            }
            catch { }
            try
            {
                if (!proc.HasExited)
                {
                    proc.Kill();
                    proc.WaitForExit(1500);
                }
            }
            catch { }
        }

        private void StopOwnedBackend()
        {
            lock (backendLock)
            {
                try
                {
                    if (ownsBackend && backendProc != null && !backendProc.HasExited)
                    {
                        KillProcessTree(backendProc);
                        AppendLog("[STOP] Backend Python dan subproses dihentikan bersih.");
                    }
                }
                catch { }
                finally
                {
                    try { if (backendProc != null) backendProc.Dispose(); } catch { }
                    backendProc = null;
                    ownsBackend = false;
                }
            }
        }

        private static string ExtractJsonField(string json, string key)
        {
            string needle = "\"" + key + "\":";
            int idx = json.IndexOf(needle, StringComparison.Ordinal);
            if (idx < 0) return "";
            int start = idx + needle.Length;
            while (start < json.Length && json[start] == ' ') start++;
            if (start >= json.Length) return "";
            if (json[start] == '"')
            {
                int end = json.IndexOf('"', start + 1);
                return end > start ? json.Substring(start + 1, end - start - 1) : "";
            }
            int cEnd = json.IndexOfAny(new[] { ',', '}' }, start);
            return cEnd > start ? json.Substring(start, cEnd - start).Trim() : "";
        }

        private void PollServerHealth()
        {
            if (Interlocked.CompareExchange(ref pollInFlight, 1, 0) != 0) return;
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try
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
                                string br = ExtractJsonField(json, "branch");
                                string cm = ExtractJsonField(json, "commit");
                                string up = ExtractJsonField(json, "uptime_s");
                                string info = (!string.IsNullOrEmpty(br) && !string.IsNullOrEmpty(cm))
                                    ? ("Git " + br + "@" + cm + " · uptime " + up + "s")
                                    : json.Replace("{", "").Replace("}", "").Replace("\"", "");
                                lblStatusBadge.Text = "ONLINE : " + this.port;
                                lblStatusBadge.ForeColor = Color.FromArgb(52, 211, 153);
                                lblTelemetry.ForeColor = Color.FromArgb(56, 189, 248);
                                lblTelemetry.Text = "LIVE http://127.0.0.1:" + this.port + "  |  " + info;
                            }
                            else
                            {
                                lblStatusBadge.Text = "OFFLINE";
                                lblStatusBadge.ForeColor = Color.FromArgb(244, 63, 94);
                                lblTelemetry.ForeColor = Color.FromArgb(248, 113, 113);
                                lblTelemetry.Text = "Endpoint: http://127.0.0.1:" + this.port + "  |  OFFLINE — Klik Restart Server untuk menyalakan backend.";
                            }
                        }));
                    }
                    catch { }
                }
                finally
                {
                    Interlocked.Exchange(ref pollInFlight, 0);
                }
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

        private void OpenReportPdf(string relPath, string titleLabel)
        {
            string pdf = Path.Combine(this.rootDir, relPath);
            if (File.Exists(pdf))
            {
                AppendLog("[PDF] Membuka " + titleLabel + ": " + pdf);
                Process.Start(new ProcessStartInfo { FileName = pdf, UseShellExecute = true });
            }
            else
            {
                AppendLog("[WARN] " + relPath + " tidak ditemukan di " + pdf);
            }
        }

        private void RunVerifySuite()
        {
            if (Interlocked.CompareExchange(ref verifyInFlight, 1, 0) != 0)
            {
                AppendLog("[TEST] Verifikasi EAS masih berjalan; mohon tunggu...");
                return;
            }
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
                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                using (Process p = Process.Start(psi))
                {
                    p.OutputDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("  " + e.Data); };
                    p.ErrorDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("[STDERR] " + e.Data); };
                    p.BeginOutputReadLine();
                    p.BeginErrorReadLine();
                    p.WaitForExit();
                    if (p.ExitCode == 0) AppendLog("[PASS] Verifikasi penuh EAS berhasil (exit=0).");
                    else AppendLog("[FAIL] Verifikasi EAS keluar dengan kode " + p.ExitCode);
                }
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal menjalankan verify_all.py: " + ex.Message);
            }
            finally
            {
                Interlocked.Exchange(ref verifyInFlight, 0);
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
                    "$s.Description = 'EAS SPS PINN Command Studio (Offline Desktop App)'; " +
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
            for (int depth = 0; depth < 2 && !File.Exists(Path.Combine(exeDir, @"dashboard\server.py")); depth++)
            {
                DirectoryInfo parent = Directory.GetParent(exeDir);
                if (parent == null) break;
                exeDir = parent.FullName;
            }

            int port = 8050;
            bool openApp = true;
            bool autoSync = false;
            bool verifyOnly = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--no-app-window" || args[i] == "--no-browser") openApp = false;
                if (args[i] == "--no-sync") autoSync = false;
                if (args[i] == "--sync") autoSync = true;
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
                    StudioControlForm.KillProcessTree(p);
                    try { if (p != null) p.Dispose(); } catch { }
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new StudioControlForm(exeDir, port, openApp, autoSync));
            return 0;
        }
    }
}
