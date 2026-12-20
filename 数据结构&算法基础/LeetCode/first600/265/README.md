# 265. 粉刷房子 II

困难 · 算法 · [原题](https://leetcode.cn/problems/paint-house-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../264/README.md) · [下一题](../266/README.md)

给每个房子从 k 种颜色中选一种，相邻颜色不同，最小化费用。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0265.Paint%20House%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用最小值和次小值排除同色前驱

只记录上一行最小费用的颜色、最小费用和另一颜色的次小费用。当前颜色与最优颜色冲突时改用次小值。

### 为什么成立

每次只禁用一个前驱颜色。最佳前驱要么仍是全局最优，要么就是排除那一个颜色后剩余的最小值。

时间复杂度为 `O(nk)，k 为颜色数`，辅助空间为 `O(1)`。

### 边界条件

次小值来自另一个下标，允许与最小值数值相同。只有一间房时也无需特别初始化第一行。

### Python 3

```python
class Solution:
    def minCostII(self, costs):
        a = b = 0
        idx = -1
        for row in costs:
            u = v = float("inf")
            winner = -1
            for i, x in enumerate(row):
                t = x + (b if i == idx else a)
                if t < u:
                    u, v = t, u
                    winner = i
                elif t < v:
                    v = t
            a, b, idx = u, v, winner
        return a
```

## C++ 与 Java 的实现细节

只保存上一行的最小费用、对应颜色和来自其他颜色的次小费用。同色时用次小值，两个颜色并列最小时允许次小值等于最小值。n 栋房、k 种颜色的时间 O(nk)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minCostII(vector<vector<int>>& costs) {
        int a = 0, b = 0, index = -1;
        for (auto& row : costs) {
            int x = INT_MAX, y = INT_MAX, p = -1;
            for (int j = 0; j < row.size(); j++) {
                int price = row[j] + (j == index ? b : a);
                if (price < x) {
                    y = x;
                    x = price;
                    p = j;
                } else if (price < y)
                    y = price;
            }
            a = x;
            b = y;
            index = p;
        }
        return a;
    }
};
```

### Java

```java
class Solution {
    public int minCostII(int[][] costs) {
        int a = 0, b = 0, index = -1;
        for (int[] row : costs) {
            int x = Integer.MAX_VALUE, y = Integer.MAX_VALUE, p = -1;
            for (int j = 0; j < row.length; j++) {
                int price = row[j] + (j == index ? b : a);
                if (price < x) {
                    y = x;
                    x = price;
                    p = j;
                } else if (price < y)
                    y = price;
            }
            a = x;
            b = y;
            index = p;
        }
        return a;
    }
}
```

## 本地复核

Python 3 通过 180 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
