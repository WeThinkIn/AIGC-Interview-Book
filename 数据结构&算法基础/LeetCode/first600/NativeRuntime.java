import java.io.*;
import java.lang.reflect.Array;
import java.math.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.*;
import java.util.regex.*;
import java.util.stream.*;

// Local node types, helpers and line-oriented output.
class NativeRuntime {
    static String fileData;
    static int fileIndex;
    static class Reader4 {
        public int read4(char[] buf) {
            int count = 0;
            while (count < 4 && fileIndex < fileData.length())
                buf[count++] = fileData.charAt(fileIndex++);
            return count;
        }
    }
    static int[][] relations;
    static class Relation {
        public boolean knows(int a, int b) {
            return relations[a][b] != 0;
        }
    }
    static class Robot {
        private final int[][] area;
        private int r, c, dir, visits;
        Robot(int[][] grid, int i, int j) {
            area = grid;
            r = i;
            c = j;
        }
        public boolean move() {
            int[] d = {-1, 0, 1, 0, -1};
            int x = r + d[dir], y = c + d[dir + 1];
            if (x < 0 || x >= area.length || y < 0 || y >= area[x].length || area[x][y] == 0)
                return false;
            r = x;
            c = y;
            return true;
        }
        public void turnRight() {
            dir = (dir + 1) % 4;
        }
        public void turnLeft() {
            dir = (dir + 3) % 4;
        }
        public void clean() {
            if (area[r][c] != 1)
                throw new AssertionError("cell revisited");
            area[r][c] = 2;
            visits++;
        }
        boolean cleaned(int expected) {
            return visits == expected;
        }
    }
    static class ListNode {
        int val;
        ListNode next;
        ListNode() {}
        ListNode(int x) {
            val = x;
        }
        ListNode(int x, ListNode y) {
            val = x;
            next = y;
        }
    }
    static class TreeNode {
        int val;
        TreeNode left, right;
        TreeNode() {}
        TreeNode(int x) {
            val = x;
        }
        TreeNode(int x, TreeNode l, TreeNode r) {
            val = x;
            left = l;
            right = r;
        }
    }
    static class Node {
        int val;
        Node left, right, prev, next, random, child, parent;
        List<Node> children = new ArrayList<>(), neighbors = new ArrayList<>();
        Node() {}
        Node(int x) {
            val = x;
        }
        Node(int x, List<Node> list) {
            val = x;
            children = list;
            neighbors = list;
        }
        Node(int x, Node a, Node b) {
            val = x;
            left = a;
            right = b;
        }
        Node(int x, Node a, Node b, Node c) {
            val = x;
            left = a;
            right = b;
            next = c;
        }
    }
    static class NestedInteger {
        Integer value;
        List<NestedInteger> data = new ArrayList<>();
        NestedInteger() {}
        NestedInteger(int x) {
            value = x;
        }
        public boolean isInteger() {
            return value != null;
        }
        public Integer getInteger() {
            return value;
        }
        public void setInteger(int x) {
            value = x;
            data.clear();
        }
        public void add(NestedInteger x) {
            value = null;
            data.add(x);
        }
        public List<NestedInteger> getList() {
            return data;
        }
    }
    static NestedInteger nestedOf(List<NestedInteger> data) {
        NestedInteger item = new NestedInteger();
        for (var x : data) item.add(x);
        return item;
    }
    static ListNode listOf(int[] values) {
        return listOf(values, null);
    }
    static ListNode listOf(int[] values, ListNode tail) {
        for (int i = values.length - 1; i >= 0; i--) tail = new ListNode(values[i], tail);
        return tail;
    }
    static ListNode advanceNode(ListNode p, int k) {
        if (k < 0)
            return null;
        while (k-- > 0 && p != null) p = p.next;
        return p;
    }
    static TreeNode treeOf(Integer[] values) {
        if (values.length == 0 || values[0] == null)
            return null;
        TreeNode root = new TreeNode(values[0]);
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        for (int i = 1; i < values.length;) {
            TreeNode p = q.remove();
            if (values[i] != null) {
                p.left = new TreeNode(values[i]);
                q.add(p.left);
            }
            i++;
            if (i < values.length && values[i] != null) {
                p.right = new TreeNode(values[i]);
                q.add(p.right);
            }
            i++;
        }
        return root;
    }
    static TreeNode lookupNode(TreeNode p, int v) {
        if (p == null || p.val == v)
            return p;
        var t = lookupNode(p.left, v);
        return t != null ? t : lookupNode(p.right, v);
    }
    static List<Integer> treeData(TreeNode root) {
        List<Integer> data = new ArrayList<>();
        List<TreeNode> q = new ArrayList<>();
        q.add(root);
        for (int i = 0; i < q.size(); i++) {
            var x = q.get(i);
            if (x == null)
                data.add(null);
            else {
                data.add(x.val);
                q.add(x.left);
                q.add(x.right);
            }
            if (i > 30000)
                throw new IllegalArgumentException("cyclic tree");
        }
        while (!data.isEmpty() && data.get(data.size() - 1) == null) data.remove(data.size() - 1);
        return data;
    }
    static List<Integer> listData(ListNode node) {
        List<Integer> vals = new ArrayList<>();
        for (; node != null; node = node.next) {
            vals.add(node.val);
            if (vals.size() > 50000)
                throw new IllegalArgumentException("cyclic list");
        }
        return vals;
    }
    static int fixtureTarget;
    static class VersionControl {
        boolean isBadVersion(int x) {
            return x >= fixtureTarget;
        }
    }
    static class GuessGame {
        int guess(int x) {
            return Integer.compare(fixtureTarget, x);
        }
    }
    static class SolBase {
        Random r = new Random(600);
        int rand7() {
            return 1 + r.nextInt(7);
        }
    }
    static void render(Object v, StringBuilder b) {
        if (v == null || v instanceof Boolean || v instanceof Number)
            b.append(v);
        else if (v instanceof TreeNode p)
            render(treeData(p), b);
        else if (v instanceof ListNode p)
            render(listData(p), b);
        else if (v instanceof NestedInteger x)
            render(x.isInteger() ? x.getInteger() : x.getList(), b);
        else if (v instanceof String || v instanceof Character) {
            b.append('"');
            for (char c : v.toString().toCharArray()) {
                if (c == '"' || c == '\\')
                    b.append('\\').append(c);
                else if (c < 32)
                    b.append(String.format("\\u%04x", (int) c));
                else
                    b.append(c);
            }
            b.append('"');
        } else if (v instanceof Iterable<?> seq) {
            b.append('[');
            boolean first = true;
            for (Object x : seq) {
                if (!first)
                    b.append(',');
                render(x, b);
                first = false;
            }
            b.append(']');
        } else if (v.getClass().isArray()) {
            b.append('[');
            for (int i = 0; i < Array.getLength(v); i++) {
                if (i != 0)
                    b.append(',');
                render(Array.get(v, i), b);
            }
            b.append(']');
        } else
            throw new IllegalArgumentException(v.getClass().getName());
    }
    static void emit(Object x) {
        StringBuilder b = new StringBuilder();
        render(x, b);
        System.out.println(b);
    }
    static void emitNull() {
        emit(null);
    }
}
