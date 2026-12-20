class Solution {
public:
    Node* treeToDoublyList(Node* root) {
        if (!root) return nullptr;
        vector<Node*> st;
        Node* head = nullptr;
        Node* prev = nullptr;
        while (root || !st.empty()) {
            while (root) {
                st.push_back(root);
                root = root->left;
            }
            root = st.back();
            st.pop_back();
            if (!prev)
                head = root;
            else {
                prev->right = root;
                root->left = prev;
            }
            prev = root;
            root = root->right;
        }
        head->left = prev;
        prev->right = head;
        return head;
    }
};
