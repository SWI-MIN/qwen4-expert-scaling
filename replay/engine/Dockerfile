FROM python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
COPY numpy /usr/local/lib/python3.12/site-packages/numpy
COPY numpy.libs /usr/local/lib/python3.12/site-packages/numpy.libs
USER 65534:65534
ENV OPENBLAS_NUM_THREADS=1
