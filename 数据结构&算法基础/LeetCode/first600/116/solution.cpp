class Solution {
public:
    Node* connect(Node* root) {
        for (Node* left = root; left != nullptr && left->left != nullptr; left = left->left) {
            for (Node* p = left; p != nullptr; p = p->next) {
                p->left->next = p->right;
                p->right->next = p->next == nullptr ? nullptr : p->next->left;
            }
        }
        return root;
    }
};
