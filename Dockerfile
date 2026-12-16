# syntax=docker/dockerfile:1
# SPDX-License-Identifier: AGPL-3.0-only
# Cross-compiles on the build platform; no emulation needed for multi-arch images.
FROM --platform=$BUILDPLATFORM golang:1.27-alpine AS build
ARG TARGETOS TARGETARCH
ARG VERSION=dev
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH \
    go build -trimpath -ldflags "-s -w -X main.version=${VERSION}" -o /out/llm-router ./cmd/llm-router

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/llm-router /llm-router
USER nonroot:nonroot
EXPOSE 8080 9090
ENTRYPOINT ["/llm-router"]
CMD ["-config", "/etc/llm-router/config.yaml"]
