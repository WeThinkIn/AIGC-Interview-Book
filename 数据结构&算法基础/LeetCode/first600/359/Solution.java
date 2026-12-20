class Logger {
    private final Map<String, Integer> last = new HashMap<>();
    public boolean shouldPrintMessage(int timestamp, String message) {
        Integer t = last.get(message);
        if (t != null && timestamp - t < 10) return false;
        last.put(message, timestamp);
        return true;
    }
}
