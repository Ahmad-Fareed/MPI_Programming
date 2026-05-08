/*
 * Minimal sal.h stub for MinGW
 * MS-MPI headers need this but MinGW doesn't ship it
 * These are just empty macros so the compiler doesn't complain
 */
#pragma once
#ifndef _SAL_H
#define _SAL_H

#define _In_
#define _Out_
#define _Inout_
#define _In_opt_
#define _Out_opt_
#define _Inout_opt_
#define _In_z_
#define _Out_z_
#define _In_count_(x)
#define _Out_count_(x)
#define _In_bytecount_(x)
#define _Out_bytecap_(x)
#define _In_reads_(x)
#define _Out_writes_(x)
#define _Out_writes_to_(x,y)
#define _Inout_count_(x)
#define _Pre_valid_
#define _Post_valid_
#define _Ret_valid_
#define _Check_return_
#define _Success_(x)
#define _When_(x,y)
#define _Null_terminated_
#define _Pre_notnull_
#define _Post_z_
#define _Printf_format_string_
#define _Analysis_assume_(x)
#define _Out_cap_(x)
#define _Pre_cap_(x)
#define _Pre_count_(x)

#endif
