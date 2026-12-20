# 416. 分割等和子集

Hot 100 · 第 89 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/partition-equal-subset-sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../152/README.md) · [下一题](../32/README.md)

判断一组正整数能否被分成两个元素和相等的子集。

**数据范围与要求**　有 1 到 200 个正整数，每项为 1 到 100。每个位置只能分给一组。总和最大为 20,000，等分时一组的目标不超过 10,000。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.59 个百分点，内存击败率低 9.28 个百分点。官网显示的内存均为 19 MB，此处按击败率区分。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764030786/) | 150/150 | 1 ms | 99.41% | 19 MB | 93.57% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764236461/) | 150/150 | 0 ms | 100.00% | 19 MB | 84.29% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764185841/) | 150/150 | 2 ms | 99.62% | 13.8 MB | 61.53% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764236478/) | 150/150 | 13 ms | 98.18% | 13.8 MB | 61.49% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764185901/) | 150/150 | 2 ms | 99.97% | 43.1 MB | 81.38% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764236497/) | 150/150 | 12 ms | 98.65% | 43.4 MB | 48.92% |

</div>

## 用整数的每一位表示一个可达和

总和为奇数直接失败。设目标 T 为总和的一半，初始只有位 0 为一。遇到 x 时，把旧位集合左移 x 位再和原集合按位或，最后仅保留 0 到 T 的位。

### 手推一例

输入为 `nums = [1,5,11,5]`。

输出 `true`。

总和 22，目标是 11。单独选 11 就能到达目标，剩余的 1、5、5 也恰好为 11。若使用布尔数组，每轮须逆序更新，避免把同一个 5 用两次。

### 为什么成立

旧位对应不选 x 的方案，左移位对应恰好加入一次 x 的方案。每轮都从旧集合生成两个分支，不会把同一个数重复使用。因为数为正，超出目标的位不可能再次回落。

时间复杂度为 `O(n·⌈T/w⌉) 字操作`，辅助空间为 `O(⌈T/w⌉) 个机器字`。

### 边界条件

Python 整数支持任意长度，位移不是固定代价。若把每个底层数字块的位数记作 w，工作量随目标的位集合长度增长。

### 如何选解法

目标是总和的一半。按目标金额倒序更新，才能保证每个数只用一次。位集合通过移位和按位或一次传播许多状态。若有大量重复数字，把次数拆成若干组能够减少移位次数，但需要先统计频数。

### Python 3 · 基础解

```python
class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total % 2:
            return False
        target = total // 2
        mask = (1 << (target + 1)) - 1
        reached = 1
        for x in nums:
            reached = (reached | (reached << x)) & mask
            if reached >> target:
                return True
        return False
```

## Python 3 · 把相同数字按二进制拆成若干组

重复出现 c 次的数可以按 1、2、4 等数量分组，最后一组取剩余个数。每一组大小不超过之前各组总数加一，因此能覆盖取零到 c 次的全部选择。每组只做一次位移并集。若目标为 T、分组数为 G、机器字长为 w，时间 O(n+G⌈(T+1)/w⌉)，辅助空间 O(⌈(T+1)/w⌉+u)，u 是不同数值个数。

### Python 3 · 对照解

```python
from collections import Counter


class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total & 1:
            return False
        target = total // 2
        if max(nums) > target:
            return False
        goal = 1 << target
        mask = (goal << 1) - 1
        reachable = 1
        for x, count in Counter(nums).items():
            group = 1
            while count:
                size = min(group, count)
                reachable |= (reachable << (size * x)) & mask
                if reachable & goal:
                    return True
                count -= size
                group *= 2
        return False
```

## C++ 与 Java 的实现细节

第 j 位表示能否拼出和 j，加入 x 时合并原位集与左移 x 位的副本。C++ 使用题目上限 10000 的位集，Java 逐个 64 位字从高到低更新。位集宽度为 W 时，空间 O(⌈W/64⌉)，时间 O(n⌈W/64⌉)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int total = accumulate(nums.begin(), nums.end(), 0);
        if (total % 2) return false;
        int goal = total / 2;
        bitset<10001> reachable;
        reachable.set(0);
        for (int x : nums) {
            reachable |= reachable << x;
            if (reachable[goal]) return true;
        }
        return false;
    }
};
```

## C++ · 倒序扫描已经可能达到的和

令一维布尔数组记录哪些和可达。处理当前元素时，从不超过目标的最大候选和向下更新，保证每个元素只使用一次。尚未处理的元素不能使当前上限超过已读元素总和，因而初期只需扫描部分数组。目标为 T，时间 O(nT)，辅助空间 O(T)。

### C++ · 对照解

```cpp
class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        if (sum % 2) return false;
        int target = sum / 2, hi = 0;
        vector<char> possible(target + 1);
        possible[0] = 1;
        for (int x : nums) {
            if (x > target) return false;
            hi = min(target, hi + x);
            for (int i = hi; i >= x; --i)
                possible[i] |= possible[i - x];
            if (possible[target]) return true;
        }
        return false;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean canPartition(int[] nums) {
        int total = 0;
        for (int x : nums) total += x;
        if (total % 2 != 0)
            return false;
        int target = total / 2;
        long[] bits = new long[1 + (target >> 6)];
        bits[0] = 1L;
        for (int x : nums) {
            int words = x >>> 6, shift = x & 63;
            for (int i = bits.length - 1; i >= words; i--) {
                long z = bits[i - words] << shift;
                if (shift != 0 && i > words)
                    z |= bits[i - words - 1] >>> (64 - shift);
                bits[i] |= z;
            }
            if ((bits[target >>> 6] & (1L << (target & 63))) != 0)
                return true;
        }
        return false;
    }
}
```

## Java · 倒序扫描已经可能达到的和

令一维布尔数组记录哪些和可达。处理当前元素时，从不超过目标的最大候选和向下更新，保证每个元素只使用一次。尚未处理的元素不能使当前上限超过已读元素总和，因而初期只需扫描部分数组。目标为 T，时间 O(nT)，辅助空间 O(T)。

### Java · 对照解

```java
class Solution {
    public boolean canPartition(int[] nums) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        if (sum % 2 != 0) return false;
        int target = sum / 2, hi = 0;
        boolean[] possible = new boolean[target + 1];
        possible[0] = true;
        for (int x : nums) {
            if (x > target) return false;
            hi = Math.min(target, hi + x);
            for (int i = hi; i >= x; --i)
                possible[i] |= possible[i - x];
            if (possible[target]) return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 11 组、C++ · 对照解 通过 2 + 11 组、Java · 基础解 通过 2 + 11 组、Java · 对照解 通过 2 + 11 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 416` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
