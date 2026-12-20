# 256. 粉刷房子

中等 · 算法 · [原题](https://leetcode.cn/problems/paint-house/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../255/README.md) · [下一题](../257/README.md)

用三种颜色给一排房子上色，相邻房子不能同色，求最小总费用。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0256.Paint%20House/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 保留末间房的三种颜色费用

分别保存上一间房刷成三种颜色时的最低累计费用。给当前房子选一种颜色时，只从另两种颜色的最低值转移。

### 为什么成立

相邻约束只与上一间房的颜色有关，较早的选择可由同一末色下的最小费用完整代表。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

三项必须同时更新，避免混用当前层与上一层。空输入费用为零。

### Python 3

```python
class Solution:
    def minCost(self, costs):
        a = b = c = 0
        for x, y, z in costs:
            a, b, c = x + min(b, c), y + min(a, c), z + min(a, b)
        return min(a, b, c)
```

## C++ 与 Java 的实现细节

保留上一栋房子分别刷三种颜色的最小总价。当前颜色只能从其他两种颜色转移，先算完新一轮再覆盖旧值。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minCost(vector<vector<int>>& costs) {
        int a = 0, b = 0, c = 0;
        for (auto& row : costs) {
            int x = row[0] + min(b, c), y = row[1] + min(a, c), z = row[2] + min(a, b);
            a = x;
            b = y;
            c = z;
        }
        return min(a, min(b, c));
    }
};
```

### Java

```java
class Solution {
    public int minCost(int[][] costs) {
        int a = 0, b = 0, c = 0;
        for (int[] row : costs) {
            int x = row[0] + Math.min(b, c), y = row[1] + Math.min(a, c),
                z = row[2] + Math.min(a, b);
            a = x;
            b = y;
            c = z;
        }
        return Math.min(a, Math.min(b, c));
    }
}
```

## 本地复核

Python 3 通过 60 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
