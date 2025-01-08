FROM python:3.10.4-buster
ENV PYTHONUNBUFFERED True

# Set working directory
WORKDIR /sic-soc-api

# Copy the project files
COPY . /sic-soc-api

# Upgrade pip and install only the API dependencies
RUN python -m pip install --upgrade pip
RUN python -m pip install pysqlite3-binary
RUN python -m pip install .[api] --no-cache-dir

# Expose the port your Flask app will use
ENV PORT=5000
ENV HOSTNAME="0.0.0.0"
EXPOSE 5000

# Run the Flask app
CMD ["python", "api/app.py"]
