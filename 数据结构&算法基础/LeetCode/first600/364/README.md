# 364. 嵌套列表加权和 II

中等 · 算法 · [原题](https://leetcode.cn/problems/nested-list-weight-sum-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../363/README.md) · [下一题](../365/README.md)

对嵌套整数按从最深层向上递增的权重求和。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0364.Nested%20List%20Weight%20Sum%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 每深入一层就让已有整数再贡献一次

从外向内遍历，维护截至当前层见到的所有整数之和。每处理完一层，就把这个累计和加入答案。

### 为什么成立

深度 d 的整数从第 d 层开始每层贡献一次，到最大深度 D 共出现 D 减 d 加一次，恰为逆向权重。

时间复杂度为 `O(n)，n 为所有嵌套项数`，辅助空间为 `O(w)，w 为最大层宽`。

### 边界条件

题设没有空子列表，最后一次非空层就对应整数的最大深度。

### Python 3

```python
class Solution:
    def depthSumInverse(self, nestedList):
        level = nestedList
        total = ans = 0
        while level:
            nxt = []
            for x in level:
                if x.isInteger():
                    total += x.getInteger()
                else:
                    nxt.extend(x.getList())
            ans += total
            level = nxt
        return ans
```

## C++ 与 Java 的实现细节

一次遍历同时维护最深整数层、普通总和以及按正向深度加权的和。用最大深度加一乘总和再减正向加权和，就得到反向权重。总对象数为 N 时耗时 O(N)，递归栈 O(嵌套深度)。

### C++

```cpp
class Solution {
public:
    int depthSumInverse(vector<NestedInteger>& nestedList) {
        int weighted = 0, total = 0, deepest = 0;
        auto dfs = [&](auto&& self, const vector<NestedInteger>& a, int d) -> void {
            for (auto& t : a)
                if (t.isInteger()) {
                    int x = t.getInteger();
                    weighted += x * d;
                    total += x;
                    deepest = max(deepest, d);
                } else
                    self(self, t.getList(), d + 1);
        };
        dfs(dfs, nestedList, 1);
        return (deepest + 1) * total - weighted;
    }
};
```

### Java

```java
class Solution {
    private void dfs(List<NestedInteger> a, int depth, int[] info) {
        for (var t : a)
            if (t.isInteger()) {
                int x = t.getInteger();
                info[0] += depth * x;
                info[1] += x;
                info[2] = Math.max(info[2], depth);
            } else
                dfs(t.getList(), depth + 1, info);
    }
    public int depthSumInverse(List<NestedInteger> nestedList) {
        int[] info = new int[3];
        dfs(nestedList, 1, info);
        return (info[2] + 1) * info[1] - info[0];
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
