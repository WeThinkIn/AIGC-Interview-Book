class Solution {
public:
    Node* inorderSuccessor(Node* node) {
        if (node->right != nullptr) {
            node = node->right;
            while (node->left != nullptr)
                node = node->left;
            return node;
        }
        while (node->parent != nullptr && node->parent->right == node)
            node = node->parent;
        return node->parent;
    }
};
