# 440. 字典序的第K小数字

困难 · 算法 · [原题](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../439/README.md) · [下一题](../441/README.md)

找出一到 n 按字典序排序后的第 k 个整数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/submissions/764049469/) | 70/70 | 1 ms | 32.12% | 19.1 MB | 49.09% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/submissions/764146945/) | 70/70 | 0 ms | 100.00% | 19 MB | 76.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按前缀子树大小跳过整段数字

从前缀一开始，逐层统计具有该前缀的数。若整棵子树都排在目标之前，就跳到下一个同层前缀，否则消耗当前根并进入最小孩子。

### 为什么成立

同一前缀的所有数字在字典序中连续。延长一位时，该层范围的两个端点都乘以十，再按 n 截断，所求数量就是整段长度。

时间复杂度为 `O(log² n)`，辅助空间为 `O(1)`。

### 边界条件

k 先减一变成还需移动的步数。半开区间右端点要用 n+1，避免漏算 n。

### Python 3 · 基础解

```python
class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            lo, hi = prefix, prefix + 1
            count = 0
            while lo <= n:
                count += min(hi, n + 1) - lo
                lo *= 10
                hi *= 10
            if count <= k:
                prefix += 1
                k -= count
            else:
                prefix *= 10
                k -= 1
        return prefix
```

## 先计完整十进制层，再补不完整末层

将当前前缀的所有后代按长度分层。完整一层含一个十次幂数量的数，只有最后一层可能被上界截断。比较排名与子树大小决定深入还是跳过。

同一前缀下的数字在字典序中连续，且前缀自身是第一项。跳过时扣除整棵子树的大小，深入时只扣前缀自身，目标的相对排名保持一致。

时间为 O(log²(n+1))，辅助空间为 O(1)。初始排名先减一，目标恰在当前前缀时直接结束。若没有不完整层则无需补计。

### Python 3 · 对照解

```python
class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            start = prefix
            width = 1
            count = 0
            while start + width - 1 <= n:
                count += width
                start *= 10
                width *= 10
            if start <= n:
                count += n - start + 1
            if count <= k:
                k -= count
                prefix += 1
            else:
                prefix *= 10
                k -= 1
        return prefix
```

## C++ 与 Java 的实现细节

按十进制前缀逐层统计整棵子树规模。排名超过该规模时跳到相邻前缀，否则沿首个孩子下行并扣除当前前缀自身。边界乘十前使用 64 位。时间 O(log² n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findKthNumber(int n, int k) {
        int prefix = 1;
        --k;
        while (k > 0) {
            long long l = prefix, r = l + 1, count = 0;
            while (l <= n) {
                count += min((long long)n + 1, r) - l;
                l *= 10;
                r *= 10;
            }
            if (count <= k) {
                k -= (int)count;
                prefix++;
            } else {
                prefix *= 10;
                k--;
            }
        }
        return prefix;
    }
};
```

### Java

```java
class Solution {
    public int findKthNumber(int n, int k) {
        int prefix = 1;
        --k;
        while (k > 0) {
            long l = prefix, r = l + 1, count = 0;
            while (l <= n) {
                count += Math.min((long) n + 1, r) - l;
                l *= 10;
                r *= 10;
            }
            if (count <= k) {
                k -= (int) count;
                prefix++;
            } else {
                prefix *= 10;
                k--;
            }
        }
        return prefix;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
