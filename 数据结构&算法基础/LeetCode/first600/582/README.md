# 582. 杀掉进程

中等 · 算法 · [原题](https://leetcode.cn/problems/kill-process/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../581/README.md) · [下一题](../583/README.md)

找出终止指定进程时一并终止的全部后代进程。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0582.Kill%20Process/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按父编号建立孩子表

把每个进程挂到父编号对应的列表下。用输出列表充当队列，从被终止进程起顺次追加孩子。

### 为什么成立

进程关系是一棵树，每个后代都有且只有一条从起点出发的向下路径，因而所有后代恰好入队一次。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(n)`。

### 边界条件

叶子没有孩子时也要返回自身。迭代遍历能处理很长的父子链。

### Python 3

```python
from collections import defaultdict


class Solution:
    def killProcess(self, pid, ppid, kill):
        children = defaultdict(list)
        for child, parent in zip(pid, ppid):
            children[parent].append(child)
        out = [kill]
        for node in out:
            out.extend(children.get(node, ()))
        return out
```

## C++ 与 Java 的实现细节

先为每个父进程收集直接孩子。从待终止的进程开始，把其全部孩子追加到结果尾部，结果列表同时充当队列。期望时间 O(n)，空间 O(n)，能处理很深的链。

### C++

```cpp
class Solution {
public:
    vector<int> killProcess(vector<int>& pid, vector<int>& ppid, int kill) {
        unordered_map<int, vector<int>> children;
        for (int i = 0; i < pid.size(); i++)
            children[ppid[i]].push_back(pid[i]);
        vector<int> ans{kill};
        for (int i = 0; i < ans.size(); i++) {
            auto p = children.find(ans[i]);
            if (p != children.end()) ans.insert(ans.end(), p->second.begin(), p->second.end());
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> killProcess(List<Integer> pid, List<Integer> ppid, int kill) {
        Map<Integer, List<Integer>> children = new HashMap<>();
        for (int i = 0; i < pid.size(); i++)
            children.computeIfAbsent(ppid.get(i), v -> new ArrayList<>()).add(pid.get(i));
        List<Integer> out = new ArrayList<>();
        out.add(kill);
        for (int i = 0; i < out.size(); i++) {
            var kids = children.get(out.get(i));
            if (kids != null) out.addAll(kids);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 1 组、Java 通过 0 + 1 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
