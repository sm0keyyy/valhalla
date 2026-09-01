# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends sudo git ca-certificates
WORKDIR /src/valhalla
COPY . .
RUN bash ./scripts/install-linux-deps.sh
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=Off -DENABLE_SINGLE_FILES_WERROR=Off \
 && make -C build -j4 \
 && make -C build install
ARG ARTIFACT
COPY --from=candidate ${ARTIFACT} ${ARTIFACT}
RUN make -C build -j4 \
 && make -C build install

FROM ghcr.io/valhalla/valhalla-scripted
RUN apt-get update \
 && apt-get install -y --no-install-recommends libjemalloc2 libmimalloc2.0 google-perftools \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/bin/valhalla_service /usr/local/bin/valhalla_service
COPY --from=build /usr/local/lib/ /usr/local/lib/
