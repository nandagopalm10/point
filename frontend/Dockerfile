FROM node:20-alpine AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# rewrites are resolved at build time in standalone output
ARG SCAN2BIM_API_INTERNAL=http://api:8800
ENV NEXT_TELEMETRY_DISABLED=1 SCAN2BIM_API_INTERNAL=$SCAN2BIM_API_INTERNAL
RUN npm run build

FROM node:20-alpine
WORKDIR /web
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1
COPY --from=build /web/.next/standalone ./
COPY --from=build /web/.next/static ./.next/static
EXPOSE 3000
CMD ["node", "server.js"]
