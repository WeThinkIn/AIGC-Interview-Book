# 238. 除了自身以外数组的乘积

Hot 100 · 第 16 题 · 普通数组

中等 · 算法 · [原题](https://leetcode.cn/problems/product-of-array-except-self/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../189/README.md) · [下一题](../41/README.md)

对数组中的每个位置，求去掉该位置之后其余所有数的乘积。

**数据范围与要求**　有 2 到 100,000 项，取值为 −30 到 30，前缀积、后缀积和每项结果都在有符号 32 位范围内。必须在线性时间内完成且不能使用除法。进阶空间要求不计输出数组。

Python 3 本次推荐[第三解](extended.py)。与内存击败率最高的版本相比，时间击败率高 16.30 个百分点，内存击败率低 16.08 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764027537/) | 25/25 | 23 ms | 74.50% | 25.1 MB | 69.79% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764235769/) | 25/25 | 26 ms | 61.03% | 25 MB | 80.20% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764237192/) | 25/25 | 21 ms | 77.33% | 25.2 MB | 64.12% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764173668/) | 25/25 | 2 ms | 55.18% | 39.4 MB | 71.01% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764235792/) | 25/25 | 1 ms | 62.13% | 39.1 MB | 99.97% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764237209/) | 25/25 | 2 ms | 55.31% | 39.2 MB | 89.90% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764173698/) | 25/25 | 2 ms | 88.49% | 70.6 MB | 44.76% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764235818/) | 25/25 | 4 ms | 2.93% | 70.9 MB | 17.67% |

</div>

## 将左右两侧的积相乘

第一次从左向右，把当前位置之前的乘积写进输出数组。第二次从右向左，用一个变量保存严格位于当前位置右边的乘积。先相乘，再把当前元素加入后缀。

### 手推一例

输入为 `nums = [4,0,-3,2]`。

输出 `[0,-24,0,0]`。

除零所在位置外，每一项的乘积都包含零。下标 1 左侧的积为 4，右侧为 −6，两者相乘得到 −24。

### 为什么成立

左右两段互不重叠，它们的并集恰为除当前项之外的全部位置。空段乘积为 1，两个端点自然适用。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

遇到一个或多个零都无需特判。后缀变量若提前更新，会把本应排除的元素乘进答案。

### 如何选解法

禁止除法。把每项左边的积写进输出，再从右向左用一个变量携带后缀积，就能达到 O(n) 时间和常数辅助空间。若数组里有多个零，所有结果必为零。先统计零的方案在这种输入下可以跳过乘法，但在无零输入上要多扫描一次。

### Python 3 · 基础解

```python
class Solution:
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        result = [1] * len(nums)
        for i in range(1, len(nums)):
            result[i] = result[i - 1] * nums[i - 1]
        suffix = 1
        for i in range(len(nums) - 1, -1, -1):
            result[i] *= suffix
            suffix *= nums[i]
        return result
```

## Python 3 · 从两端同时累乘前后缀

左右两个累积量分别保存尚未包含当前下标的前缀积和后缀积。一次循环在两个方向各写一个结果，奇数长度下中间位置会乘到两侧贡献。无须除法，出现一个或多个零时同样适用。时间 O(n)，不计返回数组的额外空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        n = len(nums)
        out = [1] * n
        left = right = 1
        for i, x in enumerate(nums):
            j = n - 1 - i
            out[i] *= left
            out[j] *= right
            if i != n - 1:
                left *= x
                right *= nums[j]
        return out
```

## Python 3 · 按零的个数提前确定输出

先统计零的个数。若至少有两个零，去掉任何一项后都还剩一个零，整行结果为零。若只有一个零，只计算它左边和右边的乘积，放到该位置。没有零时，用累乘迭代器把每个位置之前的积填入输出，再从右往左乘上后缀积。三个分支都不依赖除法。时间 O(n)，除输出外的辅助空间 O(1)。迭代器按需读取，不复制数组切片。

### Python 3 · 第三解

```python
from itertools import accumulate, islice
from math import prod
from operator import mul


class Solution:
    def productExceptSelf(self, nums):
        n = len(nums)
        zeros = nums.count(0)
        if zeros:
            out = [0] * n
            if zeros == 1:
                i = nums.index(0)
                out[i] = prod(islice(nums, i)) * prod(islice(nums, i + 1, None))
            return out
        out = list(islice(accumulate(nums, mul, initial=1), n))
        suffix = 1
        for i in range(n - 1, 0, -1):
            suffix *= nums[i]
            out[i - 1] *= suffix
        return out
```

## C++ 与 Java 的实现细节

从左向右在结果数组写入开区间前缀积，再反向乘上后缀积。无需除法，输入含零也适用。时间 O(n)，不计输出空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> out(n);
        int prod = 1;
        for (int i = 0; i < n; i++) {
            out[i] = prod;
            prod *= nums[i];
        }
        prod = 1;
        for (int i = n - 1; i >= 0; i--) {
            out[i] *= prod;
            prod *= nums[i];
        }
        return out;
    }
};
```

## C++ · 一次循环内分别推进左右乘积

在一轮中把左边累计积写到第 i 项，右边累计积写到它的镜像位置。下一轮才把刚处理的元素乘进对应的累计积。最后一次写入后不再计算无用的完整数组乘积。没有使用除法，时间 O(n)，不计答案数组的辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> ans(n, 1);
        int left = 1, right = 1;
        for (int i = 0; i < n; ++i) {
            int j = n - 1 - i;
            ans[i] *= left;
            ans[j] *= right;
            if (i + 1 < n) {
                left *= nums[i];
                right *= nums[j];
            }
        }
        return ans;
    }
};
```

## C++ · 出现两个零时跳过全部乘法

先找第一个零，然后只在它右侧继续找第二个。若有两个零，每个位置的答案都为零。只有一个零时，除该项外的所有数相乘就是唯一可能非零的结果。没有零时，把前缀积依次写入输出，再反向乘上后缀积。时间 O(n)，除输出数组外的额外空间 O(1)。不使用除法，也不用计算不参与输出的完整数组乘积。

### C++ · 第三解

```cpp
class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> answer(n);
        auto pos = find(nums.begin(), nums.end(), 0);
        if (pos != nums.end()) {
            if (find(pos + 1, nums.end(), 0) != nums.end()) return answer;
            long long product = 1;
            for (auto it = nums.begin(); it != pos; ++it)
                product *= *it;
            for (auto it = pos + 1; it != nums.end(); ++it)
                product *= *it;
            answer[pos - nums.begin()] = product;
            return answer;
        }
        answer[0] = 1;
        for (int i = 1; i < n; ++i)
            answer[i] = answer[i - 1] * nums[i - 1];
        int suffix = 1;
        for (int i = n - 1; i > 0; --i) {
            suffix *= nums[i];
            answer[i - 1] *= suffix;
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int[] productExceptSelf(int[] nums) {
        int n = nums.length;
        int[] out = new int[n];
        int prod = 1;
        for (int i = 0; i < n; i++) {
            out[i] = prod;
            prod *= nums[i];
        }
        prod = 1;
        for (int i = n - 1; i >= 0; i--) {
            out[i] *= prod;
            prod *= nums[i];
        }
        return out;
    }
}
```

## Java · 一次循环内分别推进左右乘积

在一轮中把左边累计积写到第 i 项，右边累计积写到它的镜像位置。下一轮才把刚处理的元素乘进对应的累计积。最后一次写入后不再计算无用的完整数组乘积。没有使用除法，时间 O(n)，不计答案数组的辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int[] productExceptSelf(int[] nums) {
        int n = nums.length;
        int[] ans = new int[n];
        Arrays.fill(ans, 1);
        int left = 1, right = 1;
        for (int i = 0; i < n; ++i) {
            int j = n - 1 - i;
            ans[i] *= left;
            ans[j] *= right;
            if (i + 1 < n) {
                left *= nums[i];
                right *= nums[j];
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 10 组、C++ · 对照解 通过 2 + 10 组、C++ · 第三解 通过 2 + 10 组、Java · 基础解 通过 2 + 10 组、Java · 对照解 通过 2 + 10 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 19,525 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 238` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
