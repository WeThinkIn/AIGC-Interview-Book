class Solution {
    public Node inorderSuccessor(Node node) {
        if (node.right != null) {
            node = node.right;
            while (node.left != null)
                node = node.left;
            return node;
        }
        while (node.parent != null && node.parent.right == node)
            node = node.parent;
        return node.parent;
    }
}
