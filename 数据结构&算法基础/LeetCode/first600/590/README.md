# 590. N 叉树的后序遍历

简单 · 算法 · [原题](https://leetcode.cn/problems/n-ary-tree-postorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../589/README.md) · [下一题](../591/README.md)

按先遍历全部孩子、最后访问父节点的顺序输出 N 叉树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/n-ary-tree-postorder-traversal/submissions/764148760/) | 38/38 | 58 ms | 73.05% | 20.5 MB | 99.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 将先根且从右向左的遍历整体翻转

弹出一个节点后记录其值，按从左到右的顺序将孩子压栈。这样先访问根，再由右至左处理各棵子树，最后反转整个数组。

### 为什么成立

反转后根移动到末尾，子树之间恢复从左向右的次序。每棵子树自己的遍历序列也同时反转，递归满足后序要求。

时间复杂度为 `O(n)`，辅助空间为 `O(n) 最坏情况`。

### 边界条件

这次无需反转孩子数组。最终反转使用原地 reverse，避免另外复制整个输出数组。

### Python 3

```python
class Solution:
    def postorder(self, root):
        if not root:
            return []
        stack = [root]
        ans = []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            stack.extend(node.children)
        ans.reverse()
        return ans
```

## C++ 与 Java 的实现细节

先按根、右侧孩子到左侧孩子的次序遍历，再把整段结果翻转，得到所有孩子从左到右、根最后的后序序列。每个节点只处理一次，时间 O(n)，显式栈最坏 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> postorder(Node* root) {
        vector<int> ans;
        if (!root) return ans;
        vector<Node*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            ans.push_back(p->val);
            for (auto child : p->children)
                st.push_back(child);
        }
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> postorder(Node root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            Node p = st.pop();
            out.add(p.val);
            if (p.children == null) continue;
            for (Node c : p.children)
                st.push(c);
        }
        Collections.reverse(out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 47 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
