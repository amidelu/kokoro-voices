module.exports = {
  apps: [
    {
      name: "kokoro-tts",
      cwd: __dirname + "/..",
      script: ".venv/bin/uvicorn",
      args: "app.main:app --host 127.0.0.1 --port 8010 --workers 1",
      interpreter: "none",
      max_memory_restart: "1200M",
      autorestart: true,
      restart_delay: 3000,
      env: {
        OMP_NUM_THREADS: "2",
        ORT_NUM_THREADS: "2",
        OPENBLAS_NUM_THREADS: "1",
      },
    },
  ],
};
