# 465. 最优账单平衡

困难 · 算法 · [原题](https://leetcode.cn/problems/optimal-account-balancing/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../464/README.md) · [下一题](../466/README.md)

求使所有人净余额归零需要的最少转账次数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0465.Optimal%20Account%20Balancing/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 子集动态规划统计零和组

把非零余额按某个顺序加入集合，每次前缀和回到零就能切出一个独立组。对每个集合枚举最后加入的人，最大化切分次数。

### 为什么成立

任何结清方案的连通分量都必须零和，k 人连通至少需要 k−1 条边。每个零和组让一人中转也能用至多 k−1 笔结清，因此答案是人数减最多组数。

时间复杂度为 `O(t + m·2^m)，t 笔记录，m 个非零余额`，辅助空间为 `O(2^m)`。

### 边界条件

一人参与多次交易要先抵消净额。全员余额为零时空集合直接得到零。

### Python 3

```python
from collections import defaultdict


class Solution:
    def minTransfers(self, transactions):
        balance = defaultdict(int)
        for x, y, w in transactions:
            balance[x] -= w
            balance[y] += w
        debt = [v for v in balance.values() if v]
        m = len(debt)
        totals = [0] * (1 << m)
        groups = [0] * (1 << m)
        for mask in range(1, 1 << m):
            bit = mask & -mask
            totals[mask] = totals[mask ^ bit] + debt[bit.bit_length() - 1]
            bits = mask
            best = 0
            while bits:
                bit = bits & -bits
                best = max(best, groups[mask ^ bit])
                bits -= bit
            groups[mask] = best + (totals[mask] == 0)
        return m - groups[-1]
```

## C++ 与 Java 的实现细节

先把每个人的收支抵消，再对非零余额的子集做动态规划。每多划分出一个净额为零的独立组就能少一次转账。若有 m 个非零余额，时间 O(m·2^m+交易数)，空间 O(2^m)。

### C++

```cpp
class Solution {
public:
    int minTransfers(vector<vector<int>>& transactions) {
        unordered_map<int, int> balance;
        for (auto& e : transactions) {
            balance[e[0]] -= e[2];
            balance[e[1]] += e[2];
        }
        vector<int> a;
        for (auto [_, x] : balance)
            if (x) a.push_back(x);
        int m = a.size(), limit = 1 << m;
        vector<int> sum(limit), groups(limit);
        for (int mask = 1; mask < limit; mask++) {
            int bit = mask & -mask;
            sum[mask] = sum[mask ^ bit] + a[__builtin_ctz(bit)];
            int best = 0;
            for (int r = mask; r; r &= r - 1)
                best = max(best, groups[mask ^ (r & -r)]);
            groups[mask] = best + (sum[mask] == 0);
        }
        return m - groups.back();
    }
};
```

### Java

```java
class Solution {
    public int minTransfers(int[][] transactions) {
        Map<Integer, Integer> balance = new HashMap<>();
        for (int[] e : transactions) {
            balance.merge(e[0], -e[2], Integer::sum);
            balance.merge(e[1], e[2], Integer::sum);
        }
        int[] a = new int[balance.size()];
        int m = 0;
        for (int x : balance.values())
            if (x != 0) a[m++] = x;
        int limit = 1 << m;
        int[] sum = new int[limit], groups = new int[limit];
        for (int mask = 1; mask < limit; mask++) {
            int bit = mask & -mask;
            sum[mask] = sum[mask ^ bit] + a[Integer.numberOfTrailingZeros(bit)];
            int best = 0;
            for (int r = mask; r != 0; r &= r - 1)
                best = Math.max(best, groups[mask ^ (r & -r)]);
            groups[mask] = best + (sum[mask] == 0 ? 1 : 0);
        }
        return m - groups[limit - 1];
    }
}
```

## 本地复核

Python 3 通过 141 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
