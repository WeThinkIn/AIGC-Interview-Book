# 363. 矩形区域不超过 K 的最大数值和

困难 · 算法 · [原题](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../362/README.md) · [下一题](../364/README.md)

求非空子矩形中不超过 k 的最大元素和。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/submissions/764045865/) | 36/36 | 856 ms | 66.39% | 20.1 MB | 15.97% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/submissions/764159201/) | 36/36 | 254 ms | 98.26% | 20 MB | 38.26% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 压缩短边，按前缀和排名找后继

枚举短边上的两条边界，把它们之间的值按长边压缩。扫描一维前缀和 s，在已出现的前缀中找不小于 s−k 的最小值。排序后用位集记录已出现的排名。

### 为什么成立

区间和 s−p 不超过 k 等价于 p 至少为 s−k，最小的可用 p 给出当前最大合法值。移掉小于下界的所有位后，最低置位即为最小可行排名。

时间复杂度为 `O(a²b log(b+1))，a、b 分别为短边和长边，按题设百位掩码计`，辅助空间为 `不转置时 O(b)，转置时 O(ab)`。

### 边界条件

先查询再记录本次前缀，以免选到空区间。题设长边至多一百，所以位集至多一百零一位。若矩阵高于宽，转置可减少枚举次数。

### Python 3 · 基础解

```python
from bisect import bisect_left
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for top in range(len(rows)):
            totals = [0] * w
            for bottom in range(top, len(rows)):
                totals = [a + b for a, b in zip(totals, rows[bottom])]
                sums = list(accumulate(totals, initial=0))
                order = sorted(sums)
                seen = 0
                for s in sums:
                    j = bisect_left(order, s - k)
                    avail = seen >> j
                    if avail:
                        v = s - order[j + (avail & -avail).bit_length() - 1]
                        if v == k:
                            return k
                        if v > best:
                            best = v
                    seen |= 1 << bisect_left(order, s)
        return best
```

## 先求无上界的最大段和，再按需查询有序前缀

把两条短边界之间的区域压成一维数组，先求无上界的最大子数组和。上界不可能改善答案或无约束最优已经合格时，省去有序前缀查询。

当最大段和超过 k 时，对每个右端需要找不小于当前前缀减 k 的最小旧前缀。二分正好定位这个候选，先查再插保证区间非空。

时间为 最坏 O(a²b²)，a 为短边，b 为长边，辅助空间为 O(b)，需要转置时另用 O(ab)。有序列表插入需要移动元素，最坏时间高于主版。对较多区间可直接剪枝的输入可以减少查找。

### Python 3 · 对照解

```python
from bisect import bisect_left, insort
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for i in range(len(rows)):
            sums = [0] * w
            for j in range(i, len(rows)):
                sums = [a + b for a, b in zip(sums, rows[j])]
                cur = peak = sums[0]
                for x in sums[1:]:
                    cur = x + cur if cur > 0 else x
                    if cur > peak:
                        peak = cur
                if peak <= best:
                    continue
                if peak <= k:
                    best = peak
                else:
                    order = [0]
                    for total in accumulate(sums):
                        p = bisect_left(order, total - k)
                        if p < len(order) and total - order[p] > best:
                            best = total - order[p]
                            if best == k:
                                return k
                        insort(order, total)
                if best == k:
                    return k
        return best
```

## C++ 与 Java 的实现细节

在较短的维度枚举边界，逐次更新较长维度的压缩和。对前缀和 s 找到最小的不小于 s−k 的历史前缀，两者之差即以当前位置结尾的最佳合法和。令 a、b 为短边和长边，时间 O(a²b log(b+1))，空间 O(b)。

### C++

```cpp
class Solution {
public:
    int maxSumSubmatrix(vector<vector<int>>& matrix, int k) {
        int m = matrix.size(), n = matrix[0].size(), best = INT_MIN;
        bool byRow = m <= n;
        int a = min(m, n), b = max(m, n);
        for (int l = 0; l < a; l++) {
            vector<int> sums(b);
            for (int r = l; r < a; r++) {
                set<int> prev{0};
                int s = 0;
                for (int j = 0; j < b; j++) {
                    sums[j] += byRow ? matrix[r][j] : matrix[j][r];
                    s += sums[j];
                    auto it = prev.lower_bound(s - k);
                    if (it != prev.end()) best = max(best, s - *it);
                    if (best == k) return k;
                    prev.insert(s);
                }
            }
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maxSumSubmatrix(int[][] matrix, int k) {
        int m = matrix.length, n = matrix[0].length, best = Integer.MIN_VALUE;
        boolean byRow = m <= n;
        int a = Math.min(m, n), b = Math.max(m, n);
        for (int l = 0; l < a; l++) {
            int[] sums = new int[b];
            for (int r = l; r < a; r++) {
                TreeSet<Integer> prev = new TreeSet<>();
                prev.add(0);
                int s = 0;
                for (int j = 0; j < b; j++) {
                    sums[j] += byRow ? matrix[r][j] : matrix[j][r];
                    s += sums[j];
                    Integer p = prev.ceiling(s - k);
                    if (p != null) best = Math.max(best, s - p);
                    if (best == k) return k;
                    prev.add(s);
                }
            }
        }
        return best;
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
