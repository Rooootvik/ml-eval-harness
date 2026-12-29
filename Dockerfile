FROM python:3.12-slim
WORKDIR /app
COPY harness ./harness
COPY tasks ./tasks
USER nobody
ENTRYPOINT ["python", "-m", "harness.runner"]
CMD ["--task", "sample_tabular_split"]
