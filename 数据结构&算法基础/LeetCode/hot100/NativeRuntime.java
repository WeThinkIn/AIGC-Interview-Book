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
        Node next, random;
        Node(int x) {
            val = x;
        }
    }
    static List<ListNode> nodeOrder(ListNode p) {
        List<ListNode> nodes = new ArrayList<>();
        for (; p != null; p = p.next) {
            if (nodes.size() >= 100000) throw new IllegalStateException("cyclic list");
            nodes.add(p);
        }
        return nodes;
    }
    static void ensure(boolean ok) {
        if (!ok) throw new AssertionError("input or node identity changed");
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
    static TreeNode lookupNode(TreeNode root, int value) {
        Deque<TreeNode> todo = new ArrayDeque<>();
        if (root != null) todo.push(root);
        while (!todo.isEmpty()) {
            TreeNode p = todo.pop();
            if (p.val == value) return p;
            if (p.right != null) todo.push(p.right);
            if (p.left != null) todo.push(p.left);
        }
        return null;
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
            if (i > 200001)
                throw new IllegalArgumentException("cyclic tree");
        }
        while (!data.isEmpty() && data.get(data.size() - 1) == null) data.remove(data.size() - 1);
        return data;
    }
    static List<Integer> listData(ListNode node) {
        List<Integer> vals = new ArrayList<>();
        for (; node != null; node = node.next) {
            vals.add(node.val);
            if (vals.size() > 100000)
                throw new IllegalArgumentException("cyclic list");
        }
        return vals;
    }
    static void render(Object v, StringBuilder b) {
        if (v == null || v instanceof Boolean || v instanceof Number)
            b.append(v);
        else if (v instanceof TreeNode p)
            render(treeData(p), b);
        else if (v instanceof ListNode p)
            render(listData(p), b);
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
