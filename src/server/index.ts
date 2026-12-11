import { aiColumnMapper } from "../engines/adaption-client.js";
import { createApp } from "./app.js";

const port = Number(process.env.PORT ?? 3000);
const { app, db } = createApp({ aiMapper: aiColumnMapper });

const server = app.listen(port, () => {
  console.log(`Smart Inventory AI server listening on http://localhost:${port}`);
});

function shutdown(): void {
  server.close(() => {
    db.close();
    process.exit(0);
  });
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
