class Solution {
    public String simplifyPath(String path) {
        Deque<String> dirs = new ArrayDeque<>();
        for (String d : path.split("/")) {
            if (d.isEmpty() || d.equals("."))
                continue;
            if (d.equals("..")) {
                if (!dirs.isEmpty())
                    dirs.removeLast();
            } else
                dirs.addLast(d);
        }
        return "/" + String.join("/", dirs);
    }
}
