package com.mcai.bridge;

import carpet.fakes.ServerPlayerInterface;
import carpet.helpers.EntityPlayerActionPack;
import carpet.helpers.EntityPlayerActionPack.Action;
import carpet.helpers.EntityPlayerActionPack.ActionType;
import carpet.patches.EntityPlayerMPFake;
import net.minecraft.world.level.GameType;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class McAiBridgeMod implements ModInitializer {
    public static final String MOD_ID = "mc_ai_bridge";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    private static final int VOXEL_RADIUS = 7;
    private static final int RADAR_SIZE = 32;
    private static final int RADAR_STRIDE = 8;
    private static final int MAX_ENTITIES = 32;
    private static final int UNK_TOKEN_ID = 1;
    private static final boolean ANTI_XRAY = Boolean.parseBoolean(System.getProperty("mcai.anti_xray", "true"));
    private static final Gson GSON = new GsonBuilder().serializeNulls().create();

    private final Map<String, Integer> blockVocab = new HashMap<>();
    private final Map<String, Integer> itemVocab = new HashMap<>();
    private final Map<String, Integer> entityVocab = new HashMap<>();
    private final Map<String, Integer> biomeVocab = new HashMap<>();

    private final ConcurrentLinkedQueue<PendingRequest> requestQueue = new ConcurrentLinkedQueue<>();
    private final List<PendingStep> deferredSteps = new ArrayList<>();
    private final List<PendingSpawn> pendingSpawns = new ArrayList<>();
    private final Map<String, Boolean> prevAttackMap = new HashMap<>();

    private volatile boolean running = true;
    private ServerSocket serverSocket;
    private ExecutorService clientPool;

    private record PendingRequest(JsonObject payload, CompletableFuture<JsonObject> future) {}
    private record PendingStep(String botName, CompletableFuture<JsonObject> future) {}
    private record PendingSpawn(String botName, CompletableFuture<JsonObject> future, long deadlineMs) {}

    @Override
    public void onInitialize() {
        loadVocab();

        ServerLifecycleEvents.SERVER_STARTED.register(server -> {
            int port = Integer.getInteger("mcai.port", 25599);
            startSocketServer(port);
            LOGGER.info("MC AI Bridge listening on 127.0.0.1:{}", port);
        });

        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            running = false;
            closeSocketServer();
        });

        ServerTickEvents.END_SERVER_TICK.register(this::onEndServerTick);
    }

    private void loadVocab() {
        String customPath = System.getProperty("mcai.vocab");
        List<Path> candidates = new ArrayList<>();
        if (customPath != null && !customPath.isBlank()) {
            candidates.add(Paths.get(customPath));
        }
        candidates.add(Paths.get("../../data/processed/vocab_1_21_1.json"));
        candidates.add(Paths.get("vocab_1_21_1.json"));

        Path resolved = null;
        for (Path p : candidates) {
            if (Files.isRegularFile(p)) {
                resolved = p.toAbsolutePath().normalize();
                break;
            }
        }
        if (resolved == null) {
            LOGGER.warn("vocab_1_21_1.json not found! Falling back to UNK=1 for unknown IDs.");
            return;
        }

        try {
            String raw = Files.readString(resolved, StandardCharsets.UTF_8);
            JsonObject root = JsonParser.parseString(raw).getAsJsonObject();
            readVocabMap(root, "blocks", blockVocab);
            readVocabMap(root, "items", itemVocab);
            readVocabMap(root, "entities", entityVocab);
            readVocabMap(root, "biomes", biomeVocab);
            LOGGER.info("Loaded vocab from {} (blocks={}, items={}, entities={}, biomes={})",
                    resolved, blockVocab.size(), itemVocab.size(), entityVocab.size(), biomeVocab.size());
        } catch (Exception e) {
            LOGGER.error("Failed to load vocab from {}", resolved, e);
        }
    }

    private static void readVocabMap(JsonObject root, String section, Map<String, Integer> target) {
        if (!root.has(section)) return;
        JsonObject sec = root.getAsJsonObject(section);
        if (!sec.has("token_to_id")) return;
        JsonObject mapObj = sec.getAsJsonObject("token_to_id");
        for (Map.Entry<String, JsonElement> entry : mapObj.entrySet()) {
            target.put(entry.getKey(), entry.getValue().getAsInt());
        }
    }

    private void startSocketServer(int port) {
        running = true;
        clientPool = Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "mcai-bridge-client");
            t.setDaemon(true);
            return t;
        });
        Thread acceptThread = new Thread(() -> {
            try {
                serverSocket = new ServerSocket(port, 16, InetAddress.getByName("127.0.0.1"));
                while (running) {
                    Socket client = serverSocket.accept();
                    client.setTcpNoDelay(true);
                    clientPool.submit(() -> handleClient(client));
                }
            } catch (IOException e) {
                if (running) {
                    LOGGER.error("Socket accept loop terminated unexpectedly", e);
                }
            }
        }, "mcai-bridge-accept");
        acceptThread.setDaemon(true);
        acceptThread.start();
    }

    private void closeSocketServer() {
        try {
            if (serverSocket != null && !serverSocket.isClosed()) {
                serverSocket.close();
            }
        } catch (IOException ignored) {
        }
        if (clientPool != null) {
            clientPool.shutdownNow();
        }
    }

    private void handleClient(Socket client) {
        try (
            BufferedReader reader = new BufferedReader(new InputStreamReader(client.getInputStream(), StandardCharsets.UTF_8));
            BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(client.getOutputStream(), StandardCharsets.UTF_8))
        ) {
            String line;
            while (running && (line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                JsonObject resp;
                try {
                    JsonObject req = JsonParser.parseString(line).getAsJsonObject();
                    CompletableFuture<JsonObject> future = new CompletableFuture<>();
                    requestQueue.add(new PendingRequest(req, future));
                    resp = future.get();
                } catch (Exception e) {
                    resp = errorJson("Bridge error: " + e.getMessage());
                }
                writer.write(GSON.toJson(resp));
                writer.write('\n');
                writer.flush();
            }
        } catch (Exception ignored) {
        } finally {
            try {
                client.close();
            } catch (IOException ignored) {
            }
        }
    }

    private void onEndServerTick(MinecraftServer server) {
        // 1. Check any pending async Carpet fake-player spawns.
        if (!pendingSpawns.isEmpty()) {
            long now = System.currentTimeMillis();
            List<PendingSpawn> remaining = new ArrayList<>();
            for (PendingSpawn sp : pendingSpawns) {
                ServerPlayer bot = server.getPlayerList().getPlayerByName(sp.botName());
                if (bot != null) {
                    try {
                        sp.future().complete(buildObservationResponse(server, bot));
                    } catch (Exception e) {
                        sp.future().complete(errorJson("Spawn observe failed: " + e.getMessage()));
                    }
                } else if (now > sp.deadlineMs()) {
                    sp.future().complete(errorJson("Timed out waiting for Carpet fake player: " + sp.botName()));
                } else {
                    remaining.add(sp);
                }
            }
            pendingSpawns.clear();
            pendingSpawns.addAll(remaining);
        }

        // 2. Complete any step requests from the previous tick so 1 real game tick of action occurred.
        if (!deferredSteps.isEmpty()) {
            List<PendingStep> doneList = new ArrayList<>(deferredSteps);
            deferredSteps.clear();
            for (PendingStep step : doneList) {
                try {
                    ServerPlayer bot = server.getPlayerList().getPlayerByName(step.botName());
                    if (bot == null) {
                        step.future().complete(buildDeadObservationResponse(server));
                    } else {
                        step.future().complete(buildObservationResponse(server, bot));
                    }
                } catch (Exception e) {
                    step.future().complete(errorJson("Step observe failed: " + e.getMessage()));
                }
            }
        }

        // 2. Drain newly arrived requests.
        PendingRequest req;
        while ((req = requestQueue.poll()) != null) {
            handleServerRequest(server, req.payload(), req.future());
        }
    }

    private void handleServerRequest(MinecraftServer server, JsonObject req, CompletableFuture<JsonObject> future) {
        try {
            String cmd = req.has("cmd") ? req.get("cmd").getAsString() : "";
            String botName = req.has("name") ? req.get("name").getAsString() : "ai_bot";

            switch (cmd) {
                case "ping" -> {
                    JsonObject ok = new JsonObject();
                    ok.addProperty("ok", true);
                    ok.addProperty("tick", server.getTickCount());
                    future.complete(ok);
                }
                case "command" -> {
                    String mcCmd = req.get("command").getAsString();
                    server.getCommands().performPrefixedCommand(
                            server.createCommandSourceStack().withSuppressedOutput(), mcCmd);
                    JsonObject ok = new JsonObject();
                    ok.addProperty("ok", true);
                    ok.addProperty("result", 1);
                    future.complete(ok);
                }
                case "spawn" -> {
                    ServerPlayer existing = server.getPlayerList().getPlayerByName(botName);
                    if (existing != null) {
                        future.complete(buildObservationResponse(server, existing));
                        return;
                    }
                    ServerLevel level = server.overworld();
                    BlockPos spawnPos = level.getSharedSpawnPos();
                    double x = req.has("x") ? req.get("x").getAsDouble() : spawnPos.getX() + 0.5;
                    double z = req.has("z") ? req.get("z").getAsDouble() : spawnPos.getZ() + 0.5;
                    int surfaceY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, (int) Math.floor(x), (int) Math.floor(z));
                    double y = req.has("y") ? req.get("y").getAsDouble() : surfaceY + 0.1;

                    boolean started = EntityPlayerMPFake.createFake(
                            botName, server, new Vec3(x, y, z), 0.0, 0.0, Level.OVERWORLD, GameType.SURVIVAL, false);
                    if (!started) {
                        future.complete(errorJson("EntityPlayerMPFake.createFake returned false for: " + botName));
                        return;
                    }
                    pendingSpawns.add(new PendingSpawn(botName, future, System.currentTimeMillis() + 15000L));
                }
                case "reset" -> {
                    ServerLevel level = server.overworld();
                    BlockPos spawnPos = level.getSharedSpawnPos();
                    double x = req.has("x") ? req.get("x").getAsDouble() : spawnPos.getX() + 0.5;
                    double z = req.has("z") ? req.get("z").getAsDouble() : spawnPos.getZ() + 0.5;
                    int surfaceY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, (int) Math.floor(x), (int) Math.floor(z));
                    double y = req.has("y") ? req.get("y").getAsDouble() : surfaceY + 0.1;

                    ServerPlayer bot = server.getPlayerList().getPlayerByName(botName);
                    if (bot == null) {
                        prevAttackMap.remove(botName);
                        boolean started = EntityPlayerMPFake.createFake(
                                botName, server, new Vec3(x, y, z), 0.0, 0.0, Level.OVERWORLD, GameType.SURVIVAL, false);
                        if (!started) {
                            future.complete(errorJson("Failed to respawn bot during reset: " + botName));
                            return;
                        }
                        pendingSpawns.add(new PendingSpawn(botName, future, System.currentTimeMillis() + 15000L));
                        return;
                    }

                    ((ServerPlayerInterface) bot).getActionPack().stopAll();
                    prevAttackMap.remove(botName);
                    bot.teleportTo(level, x, y, z, 0.0f, 0.0f);
                    bot.setDeltaMovement(Vec3.ZERO);
                    bot.setHealth(bot.getMaxHealth());
                    bot.getFoodData().setFoodLevel(20);
                    bot.getFoodData().setSaturation(5.0f);
                    bot.clearFire();
                    if (!req.has("clear_inventory") || req.get("clear_inventory").getAsBoolean()) {
                        bot.getInventory().clearContent();
                    }
                    future.complete(buildObservationResponse(server, bot));
                }
                case "observe" -> {
                    ServerPlayer bot = server.getPlayerList().getPlayerByName(botName);
                    if (bot == null) {
                        future.complete(buildDeadObservationResponse(server));
                    } else {
                        future.complete(buildObservationResponse(server, bot));
                    }
                }
                case "step" -> {
                    ServerPlayer bot = server.getPlayerList().getPlayerByName(botName);
                    if (bot == null) {
                        future.complete(buildDeadObservationResponse(server));
                        return;
                    }
                    JsonObject action = req.has("action") ? req.getAsJsonObject("action") : new JsonObject();
                    applyAction(bot, action);
                    // Defer completion until next END_SERVER_TICK so physics/movement execute for 1 tick
                    deferredSteps.add(new PendingStep(botName, future));
                }
                default -> future.complete(errorJson("Unknown command: " + cmd));
            }
        } catch (Exception e) {
            future.complete(errorJson("Exception handling request: " + e.getMessage()));
        }
    }

    private void applyAction(ServerPlayer bot, JsonObject action) {
        EntityPlayerActionPack pack = ((ServerPlayerInterface) bot).getActionPack();

        float dyaw = action.has("dyaw") ? action.get("dyaw").getAsFloat() : 0.0f;
        float dpitch = action.has("dpitch") ? action.get("dpitch").getAsFloat() : 0.0f;
        if (dyaw != 0.0f || dpitch != 0.0f) {
            float newYaw = bot.getYRot() + dyaw;
            float newPitch = Math.max(-90.0f, Math.min(90.0f, bot.getXRot() + dpitch));
            bot.setYRot(newYaw);
            bot.setYHeadRot(newYaw);
            bot.setYBodyRot(newYaw);
            bot.setXRot(newPitch);
        }

        int slot = action.has("hotbar_slot") ? action.get("hotbar_slot").getAsInt() : -1;
        if (slot >= 0 && slot < 9) {
            bot.getInventory().selected = slot;
        }

        boolean forward = action.has("forward") && action.get("forward").getAsBoolean();
        boolean back = action.has("back") && action.get("back").getAsBoolean();
        boolean left = action.has("left") && action.get("left").getAsBoolean();
        boolean right = action.has("right") && action.get("right").getAsBoolean();
        boolean jump = action.has("jump") && action.get("jump").getAsBoolean();
        boolean sneak = action.has("sneak") && action.get("sneak").getAsBoolean();
        boolean sprint = action.has("sprint") && action.get("sprint").getAsBoolean();
        boolean attack = action.has("attack_mine") && action.get("attack_mine").getAsBoolean();
        boolean use = action.has("use_place") && action.get("use_place").getAsBoolean();

        float fwdVal = (forward ? 1.0f : 0.0f) - (back ? 1.0f : 0.0f);
        float strafeVal = (left ? 1.0f : 0.0f) - (right ? 1.0f : 0.0f);

        String botKey = bot.getScoreboardName();
        boolean prevAttack = prevAttackMap.getOrDefault(botKey, false);
        if (!attack && prevAttack) {
            pack.stopAll();
        }

        pack.setForward(fwdVal);
        pack.setStrafing(strafeVal);
        pack.setSneaking(sneak);
        pack.setSprinting(sprint && forward && !sneak);

        if (jump) {
            pack.start(ActionType.JUMP, Action.once());
        }
        if (attack && !prevAttack) {
            pack.start(ActionType.ATTACK, Action.continuous());
        }
        prevAttackMap.put(botKey, attack);
        if (use) {
            pack.start(ActionType.USE, Action.once());
        }
    }

    private JsonObject buildObservationResponse(MinecraftServer server, ServerPlayer bot) {
        ServerLevel level = bot.serverLevel();
        BlockPos center = bot.blockPosition();

        // 1. 15x15x15 Voxel grid around bot feet (with 6-neighbor Anti-Xray surface occlusion)
        JsonArray voxels = new JsonArray(3375);
        BlockPos.MutableBlockPos cursor = new BlockPos.MutableBlockPos();
        BlockPos.MutableBlockPos nCursor = new BlockPos.MutableBlockPos();
        int surfaceCount = 0;
        int occludedCount = 0;
        for (int dy = -VOXEL_RADIUS; dy <= VOXEL_RADIUS; dy++) {
            for (int dz = -VOXEL_RADIUS; dz <= VOXEL_RADIUS; dz++) {
                for (int dx = -VOXEL_RADIUS; dx <= VOXEL_RADIUS; dx++) {
                    int wx = center.getX() + dx;
                    int wy = center.getY() + dy;
                    int wz = center.getZ() + dz;
                    cursor.set(wx, wy, wz);
                    BlockState state = level.getBlockState(cursor);
                    boolean occluded = false;
                    if (ANTI_XRAY && state.canOcclude()) {
                        occluded = isOccluding(level, nCursor, wx + 1, wy, wz)
                                && isOccluding(level, nCursor, wx - 1, wy, wz)
                                && isOccluding(level, nCursor, wx, wy + 1, wz)
                                && isOccluding(level, nCursor, wx, wy - 1, wz)
                                && isOccluding(level, nCursor, wx, wy, wz + 1)
                                && isOccluding(level, nCursor, wx, wy, wz - 1);
                    }
                    if (occluded) {
                        voxels.add(UNK_TOKEN_ID);
                        occludedCount++;
                    } else {
                        ResourceLocation key = BuiltInRegistries.BLOCK.getKey(state.getBlock());
                        int tokenId = blockVocab.getOrDefault(key.getPath(), UNK_TOKEN_ID);
                        voxels.add(tokenId);
                        if (!state.isAir()) {
                            surfaceCount++;
                        }
                    }
                }
            }
        }
        float surfaceRatio = surfaceCount / (float) Math.max(1, surfaceCount + occludedCount);

        // 2. Nearest 32 entities within 32 blocks
        AABB box = bot.getBoundingBox().inflate(32.0);
        List<Entity> nearby = level.getEntities(bot, box, e -> {
            if (e == bot || !e.isAlive()) {
                return false;
            }
            if (e instanceof ServerPlayer sp && (sp.isCreative() || sp.isSpectator())) {
                return false;
            }
            return true;
        });
        nearby.sort(Comparator.comparingDouble(e -> e.distanceToSqr(bot)));

        JsonArray entitiesArr = new JsonArray();
        int count = Math.min(nearby.size(), MAX_ENTITIES);
        for (int i = 0; i < count; i++) {
            Entity e = nearby.get(i);
            ResourceLocation eKey = BuiltInRegistries.ENTITY_TYPE.getKey(e.getType());
            int typeId = entityVocab.getOrDefault(eKey.getPath(), UNK_TOKEN_ID);
            Vec3 vel = e.getDeltaMovement();
            double dist = e.distanceTo(bot);
            float healthNorm = 1.0f;
            if (e instanceof LivingEntity living && living.getMaxHealth() > 0) {
                healthNorm = living.getHealth() / living.getMaxHealth();
            }
            float isHostile = (e instanceof Enemy) ? 1.0f : 0.0f;

            JsonArray feat = new JsonArray(12);
            feat.add(typeId);
            feat.add((float) (e.getX() - bot.getX()));
            feat.add((float) (e.getY() - bot.getY()));
            feat.add((float) (e.getZ() - bot.getZ()));
            feat.add((float) vel.x);
            feat.add((float) vel.y);
            feat.add((float) vel.z);
            feat.add(e.getYRot() / 180.0f);
            feat.add(e.getXRot() / 90.0f);
            feat.add(healthNorm);
            feat.add(isHostile);
            feat.add((float) dist);
            entitiesArr.add(feat);
        }

        // 3. 14-dim self_state
        float dimId = 0.0f;
        if (level.dimension().equals(Level.NETHER)) dimId = 1.0f;
        else if (level.dimension().equals(Level.END)) dimId = 2.0f;

        JsonArray selfState = new JsonArray(14);
        selfState.add(bot.getHealth() / Math.max(1.0f, bot.getMaxHealth()));
        selfState.add(bot.getFoodData().getFoodLevel() / 20.0f);
        selfState.add(bot.getFoodData().getSaturationLevel() / 20.0f);
        selfState.add(bot.getAirSupply() / 300.0f);
        selfState.add(bot.onGround() ? 1.0f : 0.0f);
        selfState.add(bot.isInWater() ? 1.0f : 0.0f);
        selfState.add(bot.isInLava() ? 1.0f : 0.0f);
        selfState.add(wrapDegrees(bot.getYRot()) / 180.0f);
        selfState.add(bot.getXRot() / 90.0f);
        selfState.add((float) ((bot.getY() + 64.0) / 384.0));
        selfState.add(dimId);
        selfState.add(bot.getInventory().selected / 8.0f);
        selfState.add((float) ((level.getDayTime() % 24000L) / 24000.0));
        selfState.add(level.isRaining() ? 1.0f : 0.0f);

        // 4. Hotbar items & counts
        JsonArray hotbarItems = new JsonArray(9);
        JsonArray hotbarCounts = new JsonArray(9);
        for (int s = 0; s < 9; s++) {
            ItemStack stack = bot.getInventory().getItem(s);
            if (stack.isEmpty()) {
                hotbarItems.add(0);
                hotbarCounts.add(0.0f);
            } else {
                ResourceLocation iKey = BuiltInRegistries.ITEM.getKey(stack.getItem());
                hotbarItems.add(itemVocab.getOrDefault(iKey.getPath(), UNK_TOKEN_ID));
                hotbarCounts.add(stack.getCount() / 64.0f);
            }
        }

        // 5. 8-Chunk Surface Radar (32x32 grid, stride 8 blocks -> 256x256 blocks = ±8 chunks)
        int radarCells = RADAR_SIZE * RADAR_SIZE;
        JsonArray radarHeight = new JsonArray(radarCells);
        JsonArray radarBlocks = new JsonArray(radarCells);
        JsonArray radarBiomes = new JsonArray(radarCells);
        int botY = center.getY();
        int halfSpan = RADAR_SIZE / 2;
        for (int rz = 0; rz < RADAR_SIZE; rz++) {
            for (int rx = 0; rx < RADAR_SIZE; rx++) {
                int wx = center.getX() + (rx - halfSpan) * RADAR_STRIDE + (RADAR_STRIDE / 2);
                int wz = center.getZ() + (rz - halfSpan) * RADAR_STRIDE + (RADAR_STRIDE / 2);
                cursor.set(wx, botY, wz);
                if (!level.hasChunkAt(cursor)) {
                    radarHeight.add(0.0f);
                    radarBlocks.add(0);
                    radarBiomes.add(0);
                    continue;
                }
                int topY = level.getHeight(Heightmap.Types.WORLD_SURFACE, wx, wz);
                int surfY = Math.max(level.getMinBuildHeight(), topY - 1);
                float relH = Math.max(-2.0f, Math.min(2.0f, (surfY - botY) / 64.0f));
                cursor.set(wx, surfY, wz);
                BlockState surfState = level.getBlockState(cursor);
                ResourceLocation bKey = BuiltInRegistries.BLOCK.getKey(surfState.getBlock());
                int bToken = blockVocab.getOrDefault(bKey.getPath(), UNK_TOKEN_ID);
                String biomePath = level.getBiome(cursor).unwrapKey()
                        .map(k -> k.location().getPath())
                        .orElse("plains");
                int bioToken = biomeVocab.getOrDefault(biomePath, UNK_TOKEN_ID);
                radarHeight.add(relH);
                radarBlocks.add(bToken);
                radarBiomes.add(bioToken);
            }
        }

        JsonObject obs = new JsonObject();
        obs.addProperty("ok", true);
        obs.addProperty("tick", server.getTickCount());
        obs.add("voxels", voxels);
        obs.addProperty("surface_ratio", surfaceRatio);
        obs.add("radar_height", radarHeight);
        obs.add("radar_blocks", radarBlocks);
        obs.add("radar_biomes", radarBiomes);
        obs.add("entities", entitiesArr);
        obs.add("self_state", selfState);
        obs.add("hotbar_items", hotbarItems);
        obs.add("hotbar_counts", hotbarCounts);

        JsonArray pos = new JsonArray(3);
        pos.add(bot.getX());
        pos.add(bot.getY());
        pos.add(bot.getZ());
        obs.add("pos", pos);
        obs.addProperty("yaw", wrapDegrees(bot.getYRot()));
        obs.addProperty("pitch", bot.getXRot());
        obs.addProperty("alive", bot.isAlive());
        return obs;
    }

    private static JsonObject buildDeadObservationResponse(MinecraftServer server) {
        JsonObject obs = new JsonObject();
        obs.addProperty("ok", true);
        obs.addProperty("tick", server.getTickCount());
        int totalVoxels = (VOXEL_RADIUS * 2 + 1) * (VOXEL_RADIUS * 2 + 1) * (VOXEL_RADIUS * 2 + 1);
        JsonArray voxels = new JsonArray(totalVoxels);
        for (int i = 0; i < totalVoxels; i++) voxels.add(0);
        obs.add("voxels", voxels);
        obs.add("entities", new JsonArray());
        JsonArray selfState = new JsonArray(14);
        for (int i = 0; i < 14; i++) selfState.add(0.0f);
        obs.add("self_state", selfState);
        JsonArray hbItems = new JsonArray(9);
        JsonArray hbCounts = new JsonArray(9);
        for (int i = 0; i < 9; i++) {
            hbItems.add(0);
            hbCounts.add(0.0f);
        }
        obs.add("hotbar_items", hbItems);
        obs.add("hotbar_counts", hbCounts);
        int radarCells = RADAR_SIZE * RADAR_SIZE;
        JsonArray rH = new JsonArray(radarCells);
        JsonArray rB = new JsonArray(radarCells);
        JsonArray rBio = new JsonArray(radarCells);
        for (int i = 0; i < radarCells; i++) {
            rH.add(0.0f);
            rB.add(0);
            rBio.add(0);
        }
        obs.add("radar_height", rH);
        obs.add("radar_blocks", rB);
        obs.add("radar_biomes", rBio);
        JsonArray pos = new JsonArray(3);
        pos.add(0.0);
        pos.add(0.0);
        pos.add(0.0);
        obs.add("pos", pos);
        obs.addProperty("yaw", 0.0f);
        obs.addProperty("pitch", 0.0f);
        obs.addProperty("alive", false);
        return obs;
    }

    private static boolean isOccluding(ServerLevel level, BlockPos.MutableBlockPos pos, int x, int y, int z) {
        pos.set(x, y, z);
        return level.getBlockState(pos).canOcclude();
    }

    private static float wrapDegrees(float deg) {
        float val = deg % 360.0f;
        if (val >= 180.0f) val -= 360.0f;
        if (val < -180.0f) val += 360.0f;
        return val;
    }

    private static JsonObject errorJson(String msg) {
        JsonObject err = new JsonObject();
        err.addProperty("ok", false);
        err.addProperty("error", msg);
        return err;
    }
}
