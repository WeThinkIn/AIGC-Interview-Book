# 330. 按要求补齐数组

困难 · 算法 · [原题](https://leetcode.cn/problems/patching-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../329/README.md) · [下一题](../331/README.md)

向升序正整数数组补入尽量少的数，使一到 n 都可表示为子集和。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/patching-array/submissions/764044810/) | 150/150 | 2 ms | 44.44% | 19.1 MB | 73.61% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/patching-array/submissions/764146019/) | 150/150 | 0 ms | 100.00% | 19.1 MB | 61.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 维护首个尚未能表示的正数

若已能表示零至 miss−1，读入不超过 miss 的数 x 后就能把范围扩展至 miss+x−1。下一个数过大时直接补入 miss。

### 为什么成立

出现缺口时，剩余原数都太大，任何可行方案都须补入一个不超过 miss 的数。其中 miss 能将连续范围扩展得最远，因此替换成它不会增加后续需要的补入次数。

时间复杂度为 `O(m+log n)，m 为数组长度`，辅助空间为 `O(1)`。

### 边界条件

已知范围包含零对应的空集。miss 超过目标后就可以停止，不必耗尽原数组。

### Python 3 · 基础解

```python
class Solution:
    def minPatches(self, nums, n):
        miss = 1
        i = added = 0
        while miss <= n:
            if i < len(nums) and nums[i] <= miss:
                miss += nums[i]
                i += 1
            else:
                miss *= 2
                added += 1
        return added
```

## 以二进制位数合并连续补数操作

维护最小尚未覆盖的正整数 r。若下一个数 x 太大，每次补 r 都能让覆盖上界翻倍。直接求让 r 达到 min(x,n+1) 所需的翻倍次数。

补入大于 r 的数不能覆盖当前缺口，补入小于 r 的数扩展范围更小。连续补 k 次后缺口为 r·2ᵏ，达到上界 U 的最小次数是 ⌊(U−1)/r⌋ 的二进制位数。

时间为 O(m)，m 为数组长度，按固定宽度整数计，辅助空间为 O(1)。输入耗尽后仍有缺口时，以 n+1 为目标再合并一次。二进制位数在整除及刚好达到二次幂的边界也适用。

### Python 3 · 对照解

```python
class Solution:
    def minPatches(self, nums, n):
        end = n + 1
        reach = 1
        patches = 0
        for x in nums:
            if reach >= end:
                return patches
            if x > reach:
                gap = (min(x, end) - 1) // reach
                count = gap.bit_length()
                reach <<= count
                patches += count
                if reach >= end:
                    return patches
            reach += x
        if reach < end:
            patches += (n // reach).bit_length()
        return patches
```

## C++ 与 Java 的实现细节

设最小未覆盖值为 miss。若下一个数不大于它，当前连续覆盖范围可向右扩展该数的长度。否则必须补一个不超过 miss 的数，直接补 miss 能扩展最远。时间 O(数组长度+log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minPatches(vector<int>& nums, int n) {
        long long miss = 1;
        int i = 0, ans = 0;
        while (miss <= n) {
            if (i < nums.size() && nums[i] <= miss)
                miss += nums[i++];
            else {
                miss *= 2;
                ans++;
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int minPatches(int[] nums, int n) {
        long miss = 1;
        int i = 0, ans = 0;
        while (miss <= n) {
            if (i < nums.length && nums[i] <= miss)
                miss += nums[i++];
            else {
                miss *= 2;
                ans++;
            }
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 75 组、对照解 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
