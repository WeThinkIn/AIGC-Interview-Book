class Codec {
public:
    TreeNode* encode(Node* root) {
        if (!root) return nullptr;
        auto out = new TreeNode(root->val);
        queue<pair<Node*, TreeNode*>> q;
        q.emplace(root, out);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            TreeNode** slot = &b->left;
            for (auto child : a->children) {
                *slot = new TreeNode(child->val);
                q.emplace(child, *slot);
                slot = &(*slot)->right;
            }
        }
        return out;
    }
    Node* decode(TreeNode* root) {
        if (!root) return nullptr;
        auto out = new Node(root->val);
        queue<pair<TreeNode*, Node*>> q;
        q.emplace(root, out);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            for (auto c = a->left; c; c = c->right) {
                auto child = new Node(c->val);
                b->children.push_back(child);
                q.emplace(c, child);
            }
        }
        return out;
    }
};
