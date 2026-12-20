# 428. 序列化和反序列化 N 叉树

困难 · 算法 · [原题](https://leetcode.cn/problems/serialize-and-deserialize-n-ary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../427/README.md) · [下一题](../429/README.md)

设计无状态编码，使 N 叉树节点值和孩子次序可以完整往返。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0428.Serialize%20and%20Deserialize%20N-ary%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 层序记录节点值和出度

按层序输出每个节点的值及孩子数。解码时把等待补齐的节点排队，依次数出对应数量的孩子。

### 为什么成立

父节点处理次序与编码一致，每个父节点读取的正好是其连续的孩子区间。出度为零时自然结束该分支。

时间复杂度为 `O(S)，S 为编码长度`，辅助空间为 `O(S)`。

### 边界条件

空串单独表示空树。重复值不会干扰结构，所有中间状态都局限在单次调用。

### Python 3

```python
from collections import deque


class Codec:
    def serialize(self, root):
        if root is None:
            return ""
        data = []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            children = node.children or []
            data.extend((str(node.val), str(len(children))))
            queue.extend(children)
        return " ".join(data)

    def deserialize(self, data):
        if not data:
            return None
        tokens = map(int, data.split())
        root = Node(next(tokens), [])
        queue = deque([(root, next(tokens))])
        while queue:
            node, degree = queue.popleft()
            for _ in range(degree):
                child = Node(next(tokens), [])
                node.children.append(child)
                queue.append((child, next(tokens)))
        return root
```

## C++ 与 Java 的实现细节

按层序写出节点值和孩子个数。恢复时按队列顺序为每个父节点读取相应数量的孩子，保持孩子顺序。迭代遍历不依赖递归深度。节点值位数有界时，时间和空间 O(n)。

### C++

```cpp
class Codec {
public:
    string serialize(Node* root) {
        if (!root) return "";
        string data = to_string(root->val);
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            data += " " + to_string(p->children.size());
            for (auto c : p->children) {
                q.push(c);
                data += " " + to_string(c->val);
            }
        }
        return data;
    }
    Node* deserialize(string data) {
        istringstream in(data);
        int val;
        if (!(in >> val)) return nullptr;
        Node* root = new Node(val);
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            int k;
            in >> k;
            while (k--) {
                in >> val;
                auto c = new Node(val);
                p->children.push_back(c);
                q.push(c);
            }
        }
        return root;
    }
};
```

### Java

```java
class Codec {
    public String serialize(Node root) {
        if (root == null) return "";
        StringBuilder s = new StringBuilder();
        s.append(root.val);
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            Node p = q.remove();
            s.append(' ').append(p.children == null ? 0 : p.children.size());
            if (p.children != null)
                for (Node c : p.children) {
                    s.append(' ').append(c.val);
                    q.add(c);
                }
        }
        return s.toString();
    }
    public Node deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        Node root = new Node(Integer.parseInt(in.nextToken()), new ArrayList<>());
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            Node p = q.remove();
            int k = Integer.parseInt(in.nextToken());
            while (k-- > 0) {
                Node child = new Node(Integer.parseInt(in.nextToken()), new ArrayList<>());
                p.children.add(child);
                q.add(child);
            }
        }
        return root;
    }
}
```

## 本地复核

Python 3 通过 6 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
