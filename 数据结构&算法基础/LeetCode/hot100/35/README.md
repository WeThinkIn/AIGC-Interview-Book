# 35. 搜索插入位置

Hot 100 · 第 63 题 · 二分查找

简单 · 算法 · [原题](https://leetcode.cn/problems/search-insert-position/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../51/README.md) · [下一题](../74/README.md)

在升序数组中找到目标下标。若目标不存在，返回保持顺序时应该插入的位置。

**数据范围与要求**　数组含 1 到 10,000 个严格递增的整数，元素和目标的绝对值不超过 10,000。答案可等于数组长度，要求 O(log n) 时间。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764029584/) | 68/68 | 0 ms | 100.00% | 19.8 MB | 45.08% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764231155/) | 68/68 | 0 ms | 100.00% | 19.6 MB | 83.57% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764168583/) | 68/68 | 0 ms | 100.00% | 13.2 MB | 96.80% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764231200/) | 68/68 | 0 ms | 100.00% | 13.4 MB | 65.66% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764168644/) | 68/68 | 0 ms | 100.00% | 44.3 MB | 5.82% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764231259/) | 68/68 | 0 ms | 100.00% | 44 MB | 59.93% |

</div>

## 找第一个不小于目标的位置

借助 bisect_left 在半开区间二分。小于目标的元素落在答案左侧，不小于目标的元素落在答案及其右侧。

### 手推一例

输入为 `nums = [1,4,7,9]`，`target = 5`。

输出 `2`。

目标介于 4 和 7 之间。二分结束时，下标 2 左侧的数都小于 5，下标 2 起都大于它，把 5 插入这里即可保持升序。

### 为什么成立

返回位置之前的值都比目标小，之后都大于或等于目标。若目标存在，该位置恰好是第一次出现的位置，若不存在，它就是唯一的有序插入边界。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

目标大于最大值时答案是数组长度。只需返回位置，无需真的插入并移动后缀。

### 如何选解法

这里要找到第一个大于或等于目标的位置。题目保证数组严格递增，命中后可以直接返回。若允许重复值，普通二分首次命中可能落在中间，仍需向左收缩。插入到末尾时返回数组长度，这个位置不能再拿来读取元素。

### Python 3 · 基础解

```python
from bisect import bisect_left


class Solution:
    def searchInsert(self, nums, target):
        return bisect_left(nums, target)
```

## Python 3 · 命中时直接返回，未命中时返回插入点

题目保证元素互异，找到目标就可以结束。闭区间左侧都比目标小，右侧都比目标大，区间变空时左端恰好是目标插入后应在的位置。时间 O(log(n+1))，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def searchInsert(self, nums, target):
        left, right = 0, len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            x = nums[mid]
            if x == target:
                return mid
            if x < target:
                left = mid + 1
            else:
                right = mid - 1
        return left
```

## C++ 与 Java 的实现细节

把搜索目标统一为第一个大于等于给定值的位置。半开区间允许答案恰好等于数组长度。时间 O(log n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int searchInsert(vector<int>& nums, int target) {
        return lower_bound(nums.begin(), nums.end(), target) - nums.begin();
    }
};
```

## C++ · 命中时直接返回，未命中时返回插入点

题目保证元素互异，找到目标就可以结束。闭区间左侧都比目标小，右侧都比目标大，区间变空时左端恰好是目标插入后应在的位置。时间 O(log(n+1))，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int searchInsert(vector<int>& nums, int target) {
        int lo = 0, hi = nums.size();
        --hi;
        while (lo <= hi) {
            int mid = lo + (hi - lo) / 2;
            if (nums[mid] == target) return mid;
            if (nums[mid] < target)
                lo = mid + 1;
            else
                hi = mid - 1;
        }
        return lo;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int searchInsert(int[] nums, int target) {
        int l = 0, r = nums.length;
        while (l < r) {
            int m = (l + r) >>> 1;
            if (nums[m] < target)
                l = m + 1;
            else
                r = m;
        }
        return l;
    }
}
```

## Java · 命中时直接返回，未命中时返回插入点

题目保证元素互异，找到目标就可以结束。闭区间左侧都比目标小，右侧都比目标大，区间变空时左端恰好是目标插入后应在的位置。时间 O(log(n+1))，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int searchInsert(int[] nums, int target) {
        int lo = 0, hi = nums.length;
        --hi;
        while (lo <= hi) {
            int mid = lo + (hi - lo) / 2;
            if (nums[mid] == target) return mid;
            if (nums[mid] < target)
                lo = mid + 1;
            else
                hi = mid - 1;
        }
        return lo;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,550 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 35` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
