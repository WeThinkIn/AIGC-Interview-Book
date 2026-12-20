class Solution {
public:
    Node* connect(Node* root) {
        Node* level = root;
        Node dummy(0);
        while (level != nullptr) {
            dummy.next = nullptr;
            Node* tail = &dummy;
            for (Node* p = level; p != nullptr; p = p->next) {
                if (p->left != nullptr) {
                    tail->next = p->left;
                    tail = tail->next;
                }
                if (p->right != nullptr) {
                    tail->next = p->right;
                    tail = tail->next;
                }
            }
            tail->next = nullptr;
            level = dummy.next;
        }
        return root;
    }
};
