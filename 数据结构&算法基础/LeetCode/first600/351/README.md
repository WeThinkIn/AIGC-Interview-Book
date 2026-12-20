# 351. 安卓系统手势解锁

中等 · 算法 · [原题](https://leetcode.cn/problems/android-unlock-patterns/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../350/README.md) · [下一题](../352/README.md)

统计九宫格中经过点数在指定范围内、不会越过未选中间点的不同手势。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0351.Android%20Unlock%20Patterns/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用已选点掩码判断一条连线是否可跨越中点

若两端横纵坐标的和都是偶数，预先记下必须已经访问的中点。记忆化枚举当前位置和已选集合，利用四角与四边中点的对称性减少起点。

### 为什么成立

九宫格上两点的连线最多经过一个其他格点，正是它们的整数中点。访问集合和末点完全决定可走的下一步，因此不同前缀可以共享后续计数。

时间复杂度为 `O(9²·2⁹) 上界`，辅助空间为 `O(9·2⁹)`。

### 边界条件

达到最小长度后可以立即结束，也可继续延伸到最大长度。中心点不参与四倍对称计数。

### Python 3

```python
from functools import lru_cache


class Solution:
    def numberOfPatterns(self, m, n):
        need = [[0] * 9 for _ in range(9)]
        for i in range(9):
            for j in range(9):
                if i != j and (i % 3 + j % 3) % 2 == 0 and (i // 3 + j // 3) % 2 == 0:
                    need[i][j] = 1 << ((i + j) // 2)

        @lru_cache(None)
        def extend(p, mask):
            size = mask.bit_count()
            ans = int(size >= m)
            if size < n:
                for j, bit in enumerate(need[p]):
                    if not mask >> j & 1 and mask & bit == bit:
                        ans += extend(j, mask | 1 << j)
            return ans

        return 4 * extend(0, 1) + 4 * extend(1, 2) + extend(4, 16)
```

## C++ 与 Java 的实现细节

两格连线的行列坐标和都为偶数时，连线经过一个中间格，只有已经访问它才能跨越。掩码保存已用格子，缓存掩码与终点相同的搜索结果。九宫格上时间上界 O(9²·2⁹)，空间 O(9·2⁹)。

### C++

```cpp
class Solution {
public:
    int numberOfPatterns(int m, int n) {
        int memo[512][9] = {};
        auto dfs = [&](auto&& self, int mask, int u, int len) -> int {
            if (len == n) return 1;
            int& ans = memo[mask][u];
            if (ans) return ans - 1;
            int total = len >= m;
            for (int v = 0; v < 9; v++) {
                if (mask >> v & 1) continue;
                int r = u / 3 + v / 3, c = u % 3 + v % 3;
                if (!(r % 2) && !(c % 2) && !(mask >> (r / 2 * 3 + c / 2) & 1)) continue;
                total += self(self, mask | (1 << v), v, len + 1);
            }
            ans = total + 1;
            return total;
        };
        int ans = 0;
        for (int i = 0; i < 9; i++)
            ans += dfs(dfs, 1 << i, i, 1);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private int dfs(int mask, int u, int len, int m, int n, int[][] memo) {
        if (len == n) return 1;
        if (memo[mask][u] > 0) return memo[mask][u] - 1;
        int total = len >= m ? 1 : 0;
        for (int v = 0; v < 9; v++) {
            if ((mask >> v & 1) != 0) continue;
            int r = u / 3 + v / 3, c = u % 3 + v % 3;
            if (r % 2 == 0 && c % 2 == 0 && (mask >> (r / 2 * 3 + c / 2) & 1) == 0) continue;
            total += dfs(mask | (1 << v), v, len + 1, m, n, memo);
        }
        memo[mask][u] = total + 1;
        return total;
    }
    public int numberOfPatterns(int m, int n) {
        int[][] memo = new int[512][9];
        int ans = 0;
        for (int i = 0; i < 9; i++)
            ans += dfs(1 << i, i, 1, m, n, memo);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 10 项断言、C++ 通过 0 + 10 组、Java 通过 0 + 10 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
