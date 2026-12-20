# 15. 三数之和

Hot 100 · 第 6 题 · 双指针

中等 · 算法 · [原题](https://leetcode.cn/problems/3sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Python 3 优化实例](../优化实例.md#change-15) · [上一题](../11/README.md) · [下一题](../42/README.md)

从数组中找出所有和为零的不同三元组。

**数据范围与要求**　数组长度为 3 到 3,000，元素绝对值不超过 100,000。三项来自不同下标，相同的数值三元组只返回一次。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 81.28 个百分点，内存击败率低 40.42 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 28.39 个百分点，内存击败率低 87.03 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764027139/) | 316/316 | 780 ms | 18.69% | 22 MB | 45.43% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764031404/) | 316/316 | 89 ms | 99.97% | 23.6 MB | 5.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764167103/) | 316/316 | 51 ms | 71.53% | 28.2 MB | 99.77% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764229433/) | 316/316 | 60 ms | 31.44% | 28.8 MB | 14.03% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764237104/) | 316/316 | 21 ms | 99.92% | 29.5 MB | 12.74% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764167168/) | 316/316 | 32 ms | 93.21% | 58.2 MB | 49.44% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764229480/) | 316/316 | 34 ms | 81.55% | 58.3 MB | 40.53% |

</div>

## 固定首项，再用左右指针消去候选

排序后枚举第一个值 a。另两个值从剩余区间的两端选取。总和偏小就跳过当前左值，偏大就跳过右值，恰好为零时记下并跳过两侧相同值。

### 手推一例

输入为 `nums = [-2,0,1,1,2]`。

一种合法输出 `[[-2,0,2],[-2,1,1]]`。

固定 −2 后，左右指针先指向 0 和 2，得到第一组。两指针向内收缩后，两个不同下标上的 1 又能配成第二组。若事先去重输入，就会漏掉它。

### 为什么成立

由于区间有序，和偏小时换成更小的右值只会更小，所以当前左值不可能再产生答案。对称地可以排除右值。用可达最小和、最大和还可提前终止或跳过这一轮。

时间复杂度为 `O(n²)`，辅助空间为 `O(n) 的排序工作区`。

### 边界条件

要求按值去重。三个零可以构成一个答案，排序前去掉所有重复数字会漏解。代码会修改输入顺序。

### 如何选解法

重复值越多，按不同数值枚举越划算。设总长度为 n，不同值有 d 个。先统计频数可以把枚举范围从 n² 缩到 d²，代价是保存频数和候选值。若所有数互异，排序加双指针更直接。两种方法都还要付出存储答案的空间。

### Python 3 · 基础解

```python
class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        triples = []
        for i in range(len(nums) - 2):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] > 0:
                break
            if a + nums[-1] + nums[-2] < 0:
                continue
            lo, hi = i + 1, len(nums) - 1
            while lo < hi:
                b, c = nums[lo], nums[hi]
                total = a + b + c
                if total == 0:
                    triples.append([a, b, c])
                if total <= 0:
                    while lo < hi and nums[lo] == b:
                        lo += 1
                if total >= 0:
                    while lo < hi and nums[hi] == c:
                        hi -= 1
        return triples
```

## 按符号拆分，用不同数值配对

先统计频数，单独处理三个零和带一个零的三元组。其余答案恰有两个同号数。把正、负数各自的绝对值排序，只枚举不超过对侧最大值的同号数对，查表判断另一侧是否有两者的和。

按两个同号数的绝对值从小到大枚举，每个三元组仅归入一组。若两个数相同，再检查出现次数至少为二。

时间为 期望 O(n+u²)，辅助空间为 O(u)。u 为不同数值的个数。与排序双指针相比，这种写法会多建频数表和集合。重复值多时枚举量会明显减少。

### Python 3 · 对照解

```python
from collections import Counter
from bisect import bisect_right


class Solution:
    def threeSum(self, nums):
        freq = Counter(nums)
        out = []
        if freq[0] >= 3:
            out.append([0, 0, 0])
        positive = sorted(x for x in freq if x > 0)
        negative = sorted(-x for x in freq if x < 0)
        if not negative or not positive:
            return out
        if 0 in freq:
            out.extend([-x, 0, x] for x in positive if -x in freq)
        for side, other, sign in ((positive, negative, 1), (negative, positive, -1)):
            sums = set(other)
            limit = other[-1]
            for i, x in enumerate(side):
                if x + x > limit:
                    break
                if freq[sign * x] >= 2 and x + x in sums:
                    out.append([sign * x, sign * x, -sign * (x + x)])
                stop = bisect_right(side, limit - x, i + 1)
                for y in side[i + 1 : stop]:
                    if x + y in sums:
                        out.append([sign * x, sign * y, -sign * (x + y)])
        return out
```

## C++ 与 Java 的实现细节

排序后固定第一个数，用剩余区间的两端夹逼。先比较最小和最大可达和，过滤无法凑成零的情况。时间 O(n²)，不计结果的空间主要是排序栈。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size();
        vector<vector<int>> ans;
        for (int i = 0; i + 2 < n; i++) {
            if (i && nums[i] == nums[i - 1]) continue;
            if (nums[i] + nums[i + 1] + nums[i + 2] > 0) break;
            if (nums[i] + nums[n - 1] + nums[n - 2] < 0) continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int a = nums[l], b = nums[r];
                    ans.push_back({nums[i], a, b});
                    while (l < r && nums[l] == a) l++;
                    while (l < r && nums[r] == b) r--;
                }
            }
        }
        return ans;
    }
};
```

## C++ · 只枚举不同的值，再用出现次数验证下标是否足够

先把值和频数分别写入有序表。固定第一个数时，让双指针在不同值的序列上相向移动。若三元组中有相同的数，则额外核对对应数量是否达到 2 或 3。每个非降序三元组只会被枚举一次。设不同值个数为 d，时间 O(n log n+d²)，辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size(), d = 0;
        vector<int> value(n), freq(n);
        vector<vector<int>> out;
        for (int i = 0; i < n; i++) {
            if (i == 0 || nums[i] != nums[i - 1]) value[d++] = nums[i];
            ++freq[d - 1];
        }
        for (int i = 0; i < d && value[i] <= 0; i++) {
            int l = i, r = d - 1;
            if (value[i] + 2 * value[r] < 0) continue;
            while (l <= r) {
                int sum = value[i] + value[l] + value[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int need = 1 + (l == i ? 1 : 0) + (l == r ? 1 : 0);
                    if (freq[l] >= need) out.push_back({value[i], value[l], value[r]});
                    l++;
                    r--;
                }
            }
        }
        return out;
    }
};
```

## C++ · 用两项的和直接定位第三项

先统计最小值到最大值之间的出现次数，把实际出现的不同数字按序列出。枚举 x ≤ y 时，第三项唯一地等于 −x−y，且必须满足 y ≤ −x−y。用计数表直接检查第三项是否存在。若 x=y 或 y=−x−y，就要求 y 多出现一次，两者同时成立时要出现三次。设不同值个数为 d，值域宽度为 U，时间 O(n+U+d²)。频数表占 U 个槽。虽然 values 只写入 d 个不同值，代码用 reserve 预留了 n 个位置，所以除输出外的空间为 O(U+n)。本题最多 3,000 个数，单项频次可用 unsigned short 保存。

### C++ · 第三解

```cpp
class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        auto range = minmax_element(nums.begin(), nums.end());
        int lo = *range.first, hi = *range.second;
        vector<vector<int>> result;
        if (lo > 0 || hi < 0) return result;
        vector<unsigned short> freq(hi - lo + 1);
        for (int x : nums)
            ++freq[x - lo];
        vector<int> values;
        values.reserve(nums.size());
        for (int x = lo; x <= hi; ++x)
            if (freq[x - lo]) values.push_back(x);
        for (int i = 0; i < values.size() && values[i] <= 0; ++i) {
            int x = values[i];
            int start = lower_bound(values.begin() + i, values.end(), -x - hi) - values.begin();
            for (int j = start; j < values.size(); ++j) {
                int y = values[j], z = -x - y;
                if (y > z) break;
                if (freq[z - lo] && freq[y - lo] >= 1 + (x == y) + (y == z))
                    result.push_back({x, y, z});
            }
        }
        return result;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<List<Integer>> threeSum(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length;
        List<List<Integer>> ans = new ArrayList<>();
        for (int i = 0; i + 2 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1])
                continue;
            if (nums[i] + nums[i + 1] + nums[i + 2] > 0)
                break;
            if (nums[i] + nums[n - 1] + nums[n - 2] < 0)
                continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int a = nums[l], b = nums[r];
                    ans.add(Arrays.asList(nums[i], a, b));
                    while (l < r && nums[l] == a) l++;
                    while (l < r && nums[r] == b) r--;
                }
            }
        }
        return ans;
    }
}
```

## Java · 只枚举不同的值，再用出现次数验证下标是否足够

先把值和频数分别写入有序表。固定第一个数时，让双指针在不同值的序列上相向移动。若三元组中有相同的数，则额外核对对应数量是否达到 2 或 3。每个非降序三元组只会被枚举一次。设不同值个数为 d，时间 O(n log n+d²)，辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    public List<List<Integer>> threeSum(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length, d = 0;
        int[] value = new int[n], freq = new int[n];
        List<List<Integer>> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (i == 0 || nums[i] != nums[i - 1]) value[d++] = nums[i];
            ++freq[d - 1];
        }
        for (int i = 0; i < d && value[i] <= 0; i++) {
            int l = i, r = d - 1;
            if (value[i] + 2 * value[r] < 0) continue;
            while (l <= r) {
                int sum = value[i] + value[l] + value[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int need = 1 + (l == i ? 1 : 0) + (l == r ? 1 : 0);
                    if (freq[l] >= need) out.add(Arrays.asList(value[i], value[l], value[r]));
                    l++;
                    r--;
                }
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 6446 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 11,387 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 15` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
