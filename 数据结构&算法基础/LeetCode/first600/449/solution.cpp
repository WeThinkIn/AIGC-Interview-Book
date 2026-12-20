class Codec {
public:
    string serialize(TreeNode* root) {
        if (!root) return "";
        vector<TreeNode*> st{root};
        string out;
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            out += to_string(p->val);
            out += ' ';
            if (p->right) st.push_back(p->right);
            if (p->left) st.push_back(p->left);
        }
        return out;
    }
    TreeNode* deserialize(string data) {
        istringstream input(data);
        int v;
        if (!(input >> v)) return nullptr;
        auto root = new TreeNode(v);
        vector<TreeNode*> st{root};
        while (input >> v) {
            auto cur = new TreeNode(v);
            TreeNode* parent = nullptr;
            while (!st.empty() && st.back()->val < v) {
                parent = st.back();
                st.pop_back();
            }
            if (parent)
                parent->right = cur;
            else
                st.back()->left = cur;
            st.push_back(cur);
        }
        return root;
    }
};
