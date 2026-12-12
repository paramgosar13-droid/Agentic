import { adaptionClient, aiColumnMapper } from "../engines/adaption-client.js";
import { createApp } from "./app.js";

const port = Number(process.env.PORT ?? 3000);
const { app, db } = createApp({ aiMapper: aiColumnMapper });

const server = app.listen(port, "0.0.0.0", () => {
  console.log(`Smart Inventory AI server listening on http://0.0.0.0:${port}`);
  const st = adaptionClient.getStatus();
  if (st.aiConfigured && !st.stackConfigured) {
    console.warn(
      `[WARN] ADAPTION_STACK_MODEL is unset/non-stack ("${st.adaptionModel}"); cloud agentic_memory is disabled. Run: npx tsx scripts/adaption/create-stack.ts`
    );
  }
});

function shutdown(): void {
  server.close(() => {
    db.close();
    process.exit(0);
  });
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
