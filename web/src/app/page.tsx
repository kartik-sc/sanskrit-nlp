import { Reader } from "@/components/reader/reader";
import { modelRoles } from "@/lib/research";

export default function ReaderPage() {
  return <Reader roles={modelRoles()} />;
}
