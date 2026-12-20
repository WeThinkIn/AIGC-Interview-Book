# 33. 搜索旋转排序数组

Hot 100 · 第 66 题 · 二分查找

中等 · 算法 · [原题](https://leetcode.cn/problems/search-in-rotated-sorted-array/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../34/README.md) · [下一题](../153/README.md)

在旋转后的有序数组中查找目标值，返回它在当前数组中的下标。

**数据范围与要求**　数组含 1 到 5,000 个互异的整数，由严格递增序列旋转得到。元素与目标的绝对值不超过 10,000。要求 O(log n) 时间，未命中返回 −1。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764029736/) | 198/198 | 0 ms | 100.00% | 19.1 MB | 82.65% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764230692/) | 198/198 | 0 ms | 100.00% | 19.1 MB | 82.60% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764168344/) | 198/198 | 0 ms | 100.00% | 14.9 MB | 67.39% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764230756/) | 198/198 | 0 ms | 100.00% | 14.8 MB | 97.47% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764168408/) | 198/198 | 0 ms | 100.00% | 43.1 MB | 62.66% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764230821/) | 198/198 | 0 ms | 100.00% | 42.9 MB | 93.37% |

</div>

## 利用旋转后仍然有序的半区间

检查中点是否命中，再比较左端与中点，判断左半部分是否有序。若目标处于这个有序范围内，就保留它，否则搜索另一侧。右侧有序时做对称判断。

### 手推一例

输入为 `nums = [6,7,1,2,3,4,5]`，`target = 7`。

输出 `1`。

中点的值是 2，从它到末尾的 [2,3,4,5] 已经有序。7 不在这段内，只向左查找，随后在下标 1 命中。

### 为什么成立

一次旋转至多产生一个下降断点。以中点切开后至少有一侧仍是有序段，互异条件让端点范围足以确定目标是否可能落在其中。每步排除一半区间。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

左端和中点重合时要使用小于等于。若允许重复值，端点相等可能无法确定有序侧，需额外处理。

### 如何选解法

只查一次时，可以每轮判断哪半段有序并立即缩小范围。若同一数组要查很多次，预先找出旋转点就能反复在两个有序段中定位。题面保证没有重复值，若中点与两端都相同，就不能再靠一次比较确定哪半边有序。

### Python 3 · 基础解

```python
class Solution:
    def search(self, nums, target):
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
```

## Python 3 · 先定位旋转点，把查找限制在一段内

数组没有重复值。先找最小元素的位置，它把数组分成两个递增区间。若目标不大于原数组末项，只需在后段查找，否则只需搜索前段。未旋转时前段为空。两次二分共需 O(log n) 时间和 O(1) 辅助空间。

### Python 3 · 对照解

```python
from bisect import bisect_left


class Solution:
    def search(self, nums, target):
        last = nums[-1]
        pivot = bisect_left(nums, True, key=lambda x: x <= last)
        lo, hi = (pivot, len(nums)) if target <= last else (0, pivot)
        i = bisect_left(nums, target, lo, hi)
        return i if i < hi and nums[i] == target else -1
```

## C++ 与 Java 的实现细节

无重复值时，中点两边至少有一边有序。先确认目标是否落在有序区间，再缩小一半。时间 O(log n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int search(vector<int>& nums, int target) {
        int lo = 0, hi = nums.size() - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] == target) return mid;
            if (nums[lo] <= nums[mid]) {
                if (nums[lo] <= target && target < nums[mid])
                    hi = mid - 1;
                else
                    lo = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[hi])
                    lo = mid + 1;
                else
                    hi = mid - 1;
            }
        }
        return -1;
    }
};
```

## C++ · 先定位旋转点，把查找限制在一段内

数组没有重复值。先找最小元素的位置，它把数组分成两个递增区间。若目标不大于原数组末项，只需在后段查找，否则只需搜索前段。未旋转时前段为空。两次二分共需 O(log n) 时间和 O(1) 辅助空间。

### C++ · 对照解

```cpp
class Solution {
public:
    int search(vector<int>& nums, int target) {
        int n = nums.size(), left = 0, right = n - 1;
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] > nums[n - 1])
                left = m + 1;
            else
                right = m;
        }
        if (target <= nums[n - 1])
            right = n;
        else {
            right = left;
            left = 0;
        }
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] == target) return m;
            if (nums[m] < target)
                left = m + 1;
            else
                right = m;
        }
        return -1;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int search(int[] nums, int target) {
        int lo = 0, hi = nums.length - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] == target)
                return mid;
            if (nums[lo] <= nums[mid]) {
                if (nums[lo] <= target && target < nums[mid])
                    hi = mid - 1;
                else
                    lo = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[hi])
                    lo = mid + 1;
                else
                    hi = mid - 1;
            }
        }
        return -1;
    }
}
```

## Java · 先定位旋转点，把查找限制在一段内

数组没有重复值。先找最小元素的位置，它把数组分成两个递增区间。若目标不大于原数组末项，只需在后段查找，否则只需搜索前段。未旋转时前段为空。两次二分共需 O(log n) 时间和 O(1) 辅助空间。

### Java · 对照解

```java
class Solution {
    public int search(int[] nums, int target) {
        int n = nums.length, left = 0, right = n - 1;
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] > nums[n - 1])
                left = m + 1;
            else
                right = m;
        }
        if (target <= nums[n - 1])
            right = n;
        else {
            right = left;
            left = 0;
        }
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] == target) return m;
            if (nums[m] < target)
                left = m + 1;
            else
                right = m;
        }
        return -1;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 10,240 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 33` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
