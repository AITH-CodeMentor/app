FROM node:24-bookworm-slim
RUN npm install --global --omit=dev --no-audit --no-fund @jinzcdev/leetcode-mcp-server@1.5.1 \
    && npm cache clean --force
USER node
CMD ["leetcode-mcp-server", "--site", "global", "--transport", "http", "--host", "0.0.0.0", "--port", "3000"]
