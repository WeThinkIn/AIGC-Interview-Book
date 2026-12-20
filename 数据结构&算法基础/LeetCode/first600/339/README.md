# 339. 嵌套列表加权和

中等 · 算法 · [原题](https://leetcode.cn/problems/nested-list-weight-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../338/README.md) · [下一题](../340/README.md)

按所在深度给嵌套列表中的每个整数加权求和。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0339.Nested%20List%20Weight%20Sum/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 逐层展开嵌套列表并乘当前深度

从第一层开始，遇到整数就累加整数乘当前层号，遇到列表则把它的内容加入下一层。

### 为什么成立

每个元素只能由直接包含它的列表展开一次。展开一次增加一层，因此每个整数被计算时的层号正是定义中的权重。

时间复杂度为 `O(n)，n 为嵌套对象数`，辅助空间为 `O(w)，w 为最大层宽`。

### 边界条件

负数照常参与加权。空子列表不会带来任何贡献。

### Python 3

```python
class Solution:
    def depthSum(self, nestedList):
        level = nestedList
        depth = 1
        ans = 0
        while level:
            nxt = []
            for item in level:
                if item.isInteger():
                    ans += depth * item.getInteger()
                else:
                    nxt.extend(item.getList())
            level = nxt
            depth += 1
        return ans
```

## C++ 与 Java 的实现细节

遇到整数时把它乘以当前深度，进入子列表时深度加一。总对象数为 N 时耗时 O(N)，递归栈 O(嵌套深度)。

### C++

```cpp
class Solution {
public:
    int depthSum(vector<NestedInteger>& nestedList) {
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
        return weighted;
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
    public int depthSum(List<NestedInteger> nestedList) {
        int[] info = new int[3];
        dfs(nestedList, 1, info);
        return info[0];
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
