# 153. 寻找旋转排序数组中的最小值

Hot 100 · 第 67 题 · 二分查找

中等 · 算法 · [原题](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../33/README.md) · [下一题](../4/README.md)

找出旋转后的有序数组中的最小值。

**数据范围与要求**　数组有 1 到 5,000 个互异整数，元素在 −5,000 到 5,000 之间。原升序列旋转 1 到 n 次，转满一圈仍是升序。要求 O(log n) 时间。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764029784/) | 150/150 | 0 ms | 100.00% | 19.2 MB | 38.18% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764235010/) | 150/150 | 0 ms | 100.00% | 19.1 MB | 77.18% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764172778/) | 150/150 | 0 ms | 100.00% | 13.8 MB | 90.94% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764235027/) | 150/150 | 0 ms | 100.00% | 13.8 MB | 90.77% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764172815/) | 150/150 | 0 ms | 100.00% | 43.3 MB | 9.40% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764235054/) | 150/150 | 0 ms | 100.00% | 43.1 MB | 57.59% |

</div>

## 比较中点和右端来保留最小值

维护闭区间。中点比右端大时，下降断点一定在中点右侧，左端移到 mid+1。否则右半段有序，令右端收缩到 mid。

### 手推一例

输入为 `nums = [7,8,2,3,5]`。

输出 `2`。

中点 2 小于右端 5，最小值可能就是中点，不能把它排除。将右端收至 2 后再比较 8 和 2，确认 8 及其左侧都可以排除。

### 为什么成立

若右半段跨过断点，最小值只能出现在断点右侧。若没有跨过，右端到中点之间的值都不小于中点。两种更新都保留了至少一个最小值。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

第二种更新不能写成 mid−1，中点本身可能就是最小值。没有发生有效旋转时最终会收敛到下标零。

### 如何选解法

右端值可以帮助判断最小元素在哪一边。若中点在偏小的一段，它自己仍可能是答案，需要保留。若整个区间已经严格递增，左端就是最小值。端点相等的重复值版本需要额外处理，本题的对数上界依赖元素互异。

### Python 3 · 基础解

```python
class Solution:
    def findMin(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] > nums[hi]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

## Python 3 · 相对首元素寻找第一个下降后的值

先检查首尾，若整体递增则直接返回首元素。发生旋转时，原数组前段的所有数都不小于首元素，后段都严格小于它。第一个严格小于首项的数就是最小值。时间 O(log n)，辅助空间 O(1)。题目保证没有重复元素。

### Python 3 · 对照解

```python
class Solution:
    def findMin(self, nums):
        first = nums[0]
        if first <= nums[-1]:
            return first
        lo, hi = 1, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < first:
                hi = mid
            else:
                lo = mid + 1
        return nums[lo]
```

## C++ 与 Java 的实现细节

中点比右端大说明旋转断点在右半区，否则最小值可能就是中点，需要保留。时间 O(log n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int findMin(vector<int>& nums) {
        int l = 0, r = nums.size() - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] > nums[r])
                l = mid + 1;
            else
                r = mid;
        }
        return nums[l];
    }
};
```

## C++ · 相对首元素寻找第一个下降后的值

先检查首尾，若整体递增则直接返回首元素。发生旋转时，原数组前段的所有数都不小于首元素，后段都严格小于它。第一个严格小于首项的数就是最小值。时间 O(log n)，辅助空间 O(1)。题目保证没有重复元素。

### C++ · 对照解

```cpp
class Solution {
public:
    int findMin(vector<int>& nums) {
        int first = nums[0], l = 1, r = nums.size() - 1;
        if (first <= nums[r]) return first;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] < first)
                r = mid;
            else
                l = mid + 1;
        }
        return nums[l];
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int findMin(int[] nums) {
        int l = 0, r = nums.length - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] > nums[r])
                l = mid + 1;
            else
                r = mid;
        }
        return nums[l];
    }
}
```

## Java · 相对首元素寻找第一个下降后的值

先检查首尾，若整体递增则直接返回首元素。发生旋转时，原数组前段的所有数都不小于首元素，后段都严格小于它。第一个严格小于首项的数就是最小值。时间 O(log n)，辅助空间 O(1)。题目保证没有重复元素。

### Java · 对照解

```java
class Solution {
    public int findMin(int[] nums) {
        int first = nums[0], l = 1, r = nums.length - 1;
        if (first <= nums[r]) return first;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] < first)
                r = mid;
            else
                l = mid + 1;
        }
        return nums[l];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,024 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 153` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
