class FileSystem {
    private static class Entry {
        Map<String, Entry> children = new TreeMap<>();
        StringBuilder content;
    }
    private final Entry root = new Entry();
    private Entry walk(String path) {
        Entry p = root;
        for (String name : path.split("/"))
            if (!name.isEmpty()) p = p.children.computeIfAbsent(name, v -> new Entry());
        return p;
    }
    public List<String> ls(String path) {
        Entry p = walk(path);
        if (p.content != null)
            return Collections.singletonList(path.substring(path.lastIndexOf('/') + 1));
        return new ArrayList<>(p.children.keySet());
    }
    public void mkdir(String path) {
        walk(path);
    }
    public void addContentToFile(String filePath, String content) {
        Entry p = walk(filePath);
        if (p.content == null) p.content = new StringBuilder();
        p.content.append(content);
    }
    public String readContentFromFile(String filePath) {
        return walk(filePath).content.toString();
    }
}
